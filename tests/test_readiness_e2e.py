"""端到端：拿真 HTTP 服务当 sglang，验证启动不会卡在 ``/health`` 上。

``tests/test_readiness.py`` 用假客户端钉逻辑，这里补上「真的走一遍 HTTP」的那层：
stub 二进制就是一个 HTTP 服务，``/health`` 每次都要 2.5 秒才回（真机首次生成就是这个
量级），``/ready`` 前两轮说没就绪。老实现只给 ``/health`` 1.5 秒，这个场景下必然
判成「起不来」并干等到超时。
"""

from __future__ import annotations

import os
import socket
import time
from pathlib import Path

import pytest

from sgl_cli.config.manager import ConfigManager
from sgl_cli.server.manager import ServerManager

STUB_SOURCE = """
import argparse, json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

HEALTH_SECONDS = float(os.environ.get("STUB_HEALTH_SECONDS", "2.5"))
READY_REJECTS = int(os.environ.get("STUB_READY_REJECTS", "2"))

counter = {"ready": 0}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # 别把测试输出淹了
        pass

    def _send(self, code, body=b""):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):
        if self.path == "/ready":
            counter["ready"] += 1
            return self._send(503 if counter["ready"] <= READY_REJECTS else 200)
        if self.path == "/health":
            import time as _t
            _t.sleep(HEALTH_SECONDS)
            return self._send(200)
        if self.path == "/model_info":
            return self._send(200, json.dumps({"model_path": "stub"}).encode())
        return self._send(404)


parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=30000)
args, _ = parser.parse_known_args()
print("The server is fired up and ready to roll!", flush=True)
HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def stub_binary(tmp_path: Path) -> Path:
    binary = tmp_path / "sglang"
    binary.write_text(f"#!{__import__('sys').executable}\n{STUB_SOURCE}", encoding="utf-8")
    binary.chmod(0o755)
    return binary


def _manager(tmp_path: Path, binary: Path) -> ServerManager:
    cfg = ConfigManager(config_dir=tmp_path / "cfg2")
    cfg.load()
    cfg.set("sglang.binary", str(binary))
    mgr = ServerManager(cfg)
    mgr.port_in_use = lambda port, host=None: False  # 测试里端口检查与本机无关
    return mgr


def test_start_tolerates_a_slow_health_endpoint(tmp_path: Path, stub_binary: Path) -> None:
    """慢 ``/health``（2.5s）+ 前两轮 ``/ready`` 拒绝 → 仍然要判成「起来了」。"""
    mgr = _manager(tmp_path, stub_binary)
    started = time.monotonic()
    handle = mgr.start(
        model_path="/models/M",
        host="127.0.0.1",
        port=_free_port(),
        wait_ready=True,
        ready_timeout=60.0,
    )
    assert handle is not None
    assert time.monotonic() - started < 20.0, "不该干等到超时"
    try:
        assert handle.warnings == []  # /health 最终通了，不该有提醒
    finally:
        mgr.stop()


def test_start_reports_ready_but_health_stuck(tmp_path: Path, stub_binary: Path) -> None:
    """``/health`` 永远比预算慢 → 收口成「已启动 + 提醒」，而不是卡满 ready_timeout。"""
    os.environ["STUB_HEALTH_SECONDS"] = "60"  # 永远超预算
    os.environ["STUB_READY_REJECTS"] = "0"
    try:
        mgr = _manager(tmp_path, stub_binary)
        started = time.monotonic()
        handle = mgr.start(
            model_path="/models/M",
            host="127.0.0.1",
            port=_free_port(),
            wait_ready=True,
            ready_timeout=600.0,
        )
        elapsed = time.monotonic() - started
        assert handle is not None
        assert elapsed < 120.0, f"宽限后必须收口，实际等了 {elapsed:.1f}s"
        assert any("/health" in w for w in handle.warnings), handle.warnings
    finally:
        os.environ.pop("STUB_HEALTH_SECONDS", None)
        os.environ.pop("STUB_READY_REJECTS", None)
        mgr.stop()
