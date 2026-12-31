"""就绪判定：``/ready`` 当闸门、``/health`` 当确认。

真机（Qwen4 档位，卡被另一个推理服务挤住）表现是「日志都打到 ``startup_complete``
了，菜单还干等 3 分钟一句话不说」。根因：老代码只认 ``/health`` 且只给 1.5 秒超时，
而这个端点在新版 sglang 里会**真跑一次 1 token 生成**（服务端按秒轮询，上限 20 秒）
—— 首次生成慢时每次探测都超时，就绪永远不通过。这里把这几条钉住。
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from sgl_cli.config.manager import ConfigManager
from sgl_cli.server import manager as manager_module
from sgl_cli.server.client import HEALTH_TIMEOUT, READY_TIMEOUT, ServerClient
from sgl_cli.server.manager import ServerHandle, ServerManager


class _Clock:
    """假时钟：每次 ``sleep`` 前进一格，``monotonic`` 在两次 sleep 之间保持恒定。

    必须恒定：``_wait_ready`` 把 ``deadline`` / ``started`` 存成变量，同一轮里读到
    不同的时间会让 ``deadline`` 莫名提前到期，测出来的行为就不是真的那个。
    """

    def __init__(self) -> None:
        self.step = 1.0
        self.t = 1000.0

    def now(self) -> float:
        return self.t

    def sleep(self, _seconds: float) -> None:
        self.t += self.step


class _FakeProcess:
    def __init__(self, alive: bool = True, logs: _FakeLogs | None = None) -> None:
        self._alive = alive
        self.logs = logs or _FakeLogs([])

    def is_alive(self) -> bool:
        return self._alive


class _FakeEntry:
    def __init__(self, text: str, *, event: dict[str, Any] | None = None) -> None:
        self._text = text
        self.event = event
        self.raw = text

    def text(self) -> str:
        return self._text


class _FakeLogs:
    def __init__(self, entries: list[_FakeEntry]) -> None:
        self._entries = entries

    def tail(self, count: int = 50) -> list[_FakeEntry]:
        return self._entries[-count:]


class _FakeClient:
    """按脚本回放 ``/ready`` / ``/health``，并记下每次用的超时预算。"""

    def __init__(
        self,
        *,
        ready: bool | None = True,
        health: bool = False,
        health_after: int = 0,
    ) -> None:
        self.ready_result = ready
        self.health_result = health
        self.health_after = health_after
        self.ready_calls = 0
        self.health_calls = 0
        self.health_timeouts: list[float] = []
        self.ready_timeouts: list[float] = []

    def ready(self, *, timeout: float = READY_TIMEOUT) -> bool | None:
        self.ready_calls += 1
        self.ready_timeouts.append(timeout)
        return self.ready_result

    def health(self, *, timeout: float = HEALTH_TIMEOUT) -> bool:
        self.health_calls += 1
        self.health_timeouts.append(timeout)
        if self.health_after and self.health_calls < self.health_after:
            return False
        return self.health_result


def _handle(client: _FakeClient, *, logs: list[_FakeEntry] | None = None) -> ServerHandle:
    return ServerHandle(
        process=_FakeProcess(logs=_FakeLogs(logs or [])),  # type: ignore[arg-type]
        client=client,  # type: ignore[arg-type]
        base_url="http://127.0.0.1:30000",
        model_path="/models/M",
        started_at=0.0,
    )


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(manager_module.time, "monotonic", fake.now)
    monkeypatch.setattr(manager_module.time, "sleep", fake.sleep)
    return fake


@pytest.fixture
def manager(tmp_path: Path) -> ServerManager:
    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    cfg.load()
    return ServerManager(cfg)


def test_ready_false_never_calls_health(manager: ServerManager, clock: _Clock) -> None:
    """服务自己说没就绪时不要去跑 ``/health``：那会往引擎里塞被遗弃的生成任务。"""
    client = _FakeClient(ready=False, health=True)
    assert manager._wait_ready(_handle(client), timeout=5.0) is False
    assert client.health_calls == 0


def test_health_gets_a_realistic_timeout(manager: ServerManager, clock: _Clock) -> None:
    """``/health`` 的预算必须远超 1.5 秒 —— 服务端自己最快也要 1 秒才可能回 200。"""
    client = _FakeClient(ready=True, health=True)
    assert manager._wait_ready(_handle(client), timeout=5.0) is True
    assert client.health_timeouts and all(t >= 5.0 for t in client.health_timeouts)


def test_health_may_take_a_few_rounds(manager: ServerManager, clock: _Clock) -> None:
    """慢首次生成不是死：前几轮失败、后面通了就算就绪。"""
    client = _FakeClient(ready=True, health=True, health_after=3)
    assert manager._wait_ready(_handle(client), timeout=60.0) is True
    assert client.health_calls >= 3


def test_ready_true_but_health_stuck_returns_with_warning(
    manager: ServerManager, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/ready`` 通了、``/health`` 永远不过 → 收口成「已启动 + 提醒」，不许干等满超时。"""

    monkeypatch.setattr(ServerManager, "HEALTH_GRACE_SECONDS", 30.0)
    client = _FakeClient(ready=True, health=False)
    handle = _handle(client)
    started = clock.t
    assert manager._wait_ready(handle, timeout=180.0) is True
    assert clock.t - started < 60.0, "宽限到点就该收口，不能卡满 ready_timeout"
    assert any("/health" in w for w in handle.warnings), handle.warnings


def test_old_sglang_without_ready_falls_back_to_health(
    manager: ServerManager, clock: _Clock
) -> None:
    """老版本没有 ``/ready``（客户端回 None）→ 退回只认 ``/health``。"""
    client = _FakeClient(ready=None, health=True)
    assert manager._wait_ready(_handle(client), timeout=5.0) is True
    assert client.health_calls >= 1


def test_progress_never_goes_silent(
    manager: ServerManager, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """里程碑不动（真机就卡在 ``startup_complete`` 之后）也得说一句在等什么。

    但 /health 态只报一次：真机上每 5 秒刷一条「/health 未通过（已等 Ns）」
    几百秒，就是用户要去掉的噪声。
    """

    monkeypatch.setattr(ServerManager, "PROGRESS_INTERVAL", 2.0)
    monkeypatch.setattr(ServerManager, "HEALTH_GRACE_SECONDS", 6.0)
    client = _FakeClient(ready=True, health=False)
    handle = _handle(
        client,
        logs=[_FakeEntry("ignored", event={"kind": "milestone", "name": "startup_complete"})],
    )
    seen: list[str] = []
    assert manager._wait_ready(handle, timeout=60.0, on_progress=seen.append) is True
    assert seen[0] == "startup_complete", seen
    health_msgs = [msg for msg in seen if "health" in msg.lower()]
    assert len(health_msgs) == 1, seen  # 只报一次，不刷屏


def test_ready_state_still_reports_periodically(
    manager: ServerManager, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """/ready 还没通（服务在加载）时按间隔报「已等 Ns」，不许闷头等。"""

    monkeypatch.setattr(ServerManager, "PROGRESS_INTERVAL", 2.0)
    client = _FakeClient(ready=False, health=True)
    seen: list[str] = []
    assert manager._wait_ready(_handle(client), timeout=5.0, on_progress=seen.append) is False
    assert len(seen) >= 2, seen
    assert all("/ready" in msg for msg in seen), seen


def test_is_access_log_matches_uvicorn_only() -> None:
    from sgl_cli.server.logs import is_access_log

    assert is_access_log(
        'INFO:     127.0.0.1:54504 - "GET /ready HTTP/1.1" 503 Service Unavailable'
    )
    assert is_access_log('INFO:     127.0.0.1:54504 - "POST /generate HTTP/1.1" 200 OK')
    assert not is_access_log("[2026-12-31 10:00:00 DP0 TP2] Prefill batch. #new-seq: 1")
    assert not is_access_log("INFO: server started")
    # 看板尾读日志文件时行首带落盘前缀，同样要认出来
    assert is_access_log(
        '2026-12-31 10:16:07 [stdout] INFO:     127.0.0.1:32774 - "GET /ready HTTP/1.1" 503 Service Unavailable'
    )
    # 真机落盘行：落盘前缀 + 引擎自己的 [时间] 前缀，两段都要吃掉
    assert is_access_log(
        '2026-12-31 10:08:35 [stdout] [2026-12-31 10:08:35] INFO:     127.0.0.1:56038 - "GET /ready HTTP/1.1" 503 Service Unavailable'
    )


def test_progress_skips_uvicorn_access_lines(manager: ServerManager, clock: _Clock) -> None:
    """每秒轮询刷出的 ``GET /ready 503`` 不是进度，进度行不许拿它当消息。"""

    access = 'INFO:     127.0.0.1:54504 - "GET /ready HTTP/1.1" 503 Service Unavailable'
    client = _FakeClient(ready=False, health=True)
    handle = _handle(client, logs=[_FakeEntry(access)])
    assert manager._progress_from_logs(handle) == ""


def test_dead_process_is_not_reported_ready(manager: ServerManager, clock: _Clock) -> None:
    client = _FakeClient(ready=True, health=True)
    handle = _handle(client)
    handle.process = _FakeProcess(alive=False)  # type: ignore[assignment]
    assert manager._wait_ready(handle, timeout=5.0) is False
    assert client.health_calls == 0


# ---------------------------------------------------------------- 客户端探测


def test_client_ready_maps_404_to_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """404 = 这版本没这端点，必须回 None 让调用方退回 ``/health``，不能当 False 判死。"""
    import httpx

    from sgl_cli.server import client as client_module

    def _get(url: str, **_kw: Any) -> httpx.Response:
        return httpx.Response(404, request=httpx.Request("GET", url))

    monkeypatch.setattr(client_module.httpx, "get", _get)
    assert ServerClient("http://127.0.0.1:30000").ready() is None


def test_client_ready_true_and_false(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from sgl_cli.server import client as client_module

    codes = {"code": 200}

    def _get(url: str, **_kw: Any) -> httpx.Response:
        return httpx.Response(codes["code"], request=httpx.Request("GET", url))

    monkeypatch.setattr(client_module.httpx, "get", _get)
    client = ServerClient("http://127.0.0.1:30000")
    assert client.ready() is True
    codes["code"] = 503
    assert client.ready() is False


def test_client_health_network_error_is_false_not_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from sgl_cli.server import client as client_module

    def _boom(url: str, **_kw: Any) -> httpx.Response:
        raise httpx.ConnectTimeout("boom", request=httpx.Request("GET", url))

    monkeypatch.setattr(client_module.httpx, "get", _boom)
    assert ServerClient("http://127.0.0.1:30000").health() is False


def test_probe_client_ignores_env_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """本机探测绝不能走代理。

    真机现场：开发机为拉 GitHub 导出了 ``http_proxy``，菜单继承后探测被送到外网
    代理 —— 代理访问不了本机端口，``ready()`` 于是回 ``None``（既不真也不假），
    就绪循环既不前进也不触发宽限，界面一直挂着「/health 未通过」。
    """
    import socket
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # noqa: D102 - 别污染测试输出
            pass

        def do_GET(self):  # noqa: N802 - 标准库约定
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    server = HTTPServer(("127.0.0.1", port), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 指向必然连不上的地址：走了代理就一定失败
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.setenv("https_proxy", "http://127.0.0.1:1")
        monkeypatch.setenv("all_proxy", "http://127.0.0.1:1")
        client = ServerClient(f"http://127.0.0.1:{port}")
        assert client.ready() is True
        assert client.health() is True
    finally:
        server.shutdown()
        thread.join(timeout=5)


def test_probe_client_never_targets_wildcard_host(tmp_path: Path) -> None:
    """``--host 0.0.0.0`` 是监听地址，不是探测地址（绑 ``::`` 时那种地址压根连不上）。"""
    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    cfg.load()
    mgr = ServerManager(cfg)
    assert mgr.client("0.0.0.0", 30000).base_url == "http://127.0.0.1:30000"
    assert mgr.client("::", 30000).base_url == "http://127.0.0.1:30000"
    assert mgr.client("192.168.1.5", 30000).base_url == "http://192.168.1.5:30000"
