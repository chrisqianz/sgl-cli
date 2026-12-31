"""Ctrl+C 打断 ``manager.start`` 等待时，服务进程不该静默留在后台。

子进程用 ``start_new_session=True`` 独立成组，终端 Ctrl-C 只打到
sgl-cli 本身。以前 ``_serve_started`` 只接 ``Exception``，KeyboardInterrupt
原样冒泡 → main 返回 130，进程无人认领。修法：接住中断，交互终端问
「保持后台运行 / 强制中止」，非交互直接停掉。
"""

from __future__ import annotations

from typing import Any

import pytest

from sgl_cli.cli.commands import server_cmds
from sgl_cli.i18n import t


class _Handle:
    running = True


class _Manager:
    def __init__(self, handle: Any = None) -> None:
        self._handle = handle
        self.stopped = False

    @property
    def handle(self) -> Any:
        return self._handle

    def stop(self, **_kw: Any) -> str:
        self.stopped = True
        return "graceful"

    def start(self, **_kw: Any) -> None:
        raise KeyboardInterrupt


def _patch_tty(monkeypatch: pytest.MonkeyPatch, tty: bool) -> None:
    class _Stdin:
        @staticmethod
        def isatty() -> bool:
            return tty

    monkeypatch.setattr(server_cmds.sys, "stdin", _Stdin())


def test_interrupt_keep_runs_in_background(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = _Manager(_Handle())
    _patch_tty(monkeypatch, True)
    from sgl_cli.ui import navigation

    monkeypatch.setattr(navigation, "unified_prompt", lambda *_a, **_k: t("serve.interrupt_keep"))
    assert server_cmds._handle_interrupt(manager) == 0
    assert manager.stopped is False


def test_interrupt_stop_kills_the_process(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = _Manager(_Handle())
    _patch_tty(monkeypatch, True)
    from sgl_cli.ui import navigation

    monkeypatch.setattr(navigation, "unified_prompt", lambda *_a, **_k: t("serve.interrupt_stop"))
    assert server_cmds._handle_interrupt(manager) == 130
    assert manager.stopped is True


def test_interrupt_without_tty_stops_without_asking(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = _Manager(_Handle())
    _patch_tty(monkeypatch, False)
    from sgl_cli.ui import navigation

    monkeypatch.setattr(
        navigation,
        "unified_prompt",
        lambda *_a, **_k: pytest.fail("非交互不该弹窗"),
    )
    assert server_cmds._handle_interrupt(manager) == 130
    assert manager.stopped is True


def test_interrupt_with_no_process_just_returns_130(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = _Manager(None)
    _patch_tty(monkeypatch, True)
    assert server_cmds._handle_interrupt(manager) == 130
    assert manager.stopped is False


def test_serve_started_interrupt_goes_through_interrupt_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """manager.start 抛 KeyboardInterrupt → 走 _handle_interrupt，不原样冒泡。"""
    manager = _Manager(_Handle())

    monkeypatch.setattr(server_cmds, "_record_usage", lambda *a, **k: None)
    monkeypatch.setattr(server_cmds, "_handle_interrupt", lambda _mgr: 0)

    assert server_cmds._serve_started(manager, _ns(), None, "/m", {}, object()) == 0


def _ns() -> Any:
    import argparse

    return argparse.Namespace(
        background=False,
        wait_ready=True,
        host="0.0.0.0",
        port=30000,
        enable_metrics=None,
        ready_timeout=None,
    )


def test_serve_dashboard_defaults_to_overview(monkeypatch: pytest.MonkeyPatch) -> None:
    """``serve --dashboard`` 也默认 overview，不直接 run() 用已存 panes。"""

    class _StartedHandle:
        base_url = "http://127.0.0.1:30000"
        pid = 1234
        model_path = "/m"
        process = None
        warnings: list[str] = []

        def status(self) -> str:
            return "healthy"

    class _StartedManager:
        def start(self, **_kw: Any) -> _StartedHandle:
            return _StartedHandle()

    class _FakeApp:
        def __init__(self, *_a: Any, **_k: Any) -> None:
            self.applied: list[str] = []

        def apply_layout_preset(self, name: str) -> bool:
            self.applied.append(name)
            return True

        def run(self) -> int:
            return 0

    apps: list[_FakeApp] = []

    def _make(*a: Any, **k: Any) -> _FakeApp:
        app = _FakeApp(*a, **k)
        apps.append(app)
        return app

    monkeypatch.setattr("sgl_cli.ui.dashboard.DashboardApp", _make)
    monkeypatch.setattr(server_cmds, "_record_usage", lambda *a, **k: None)
    monkeypatch.setattr(server_cmds, "emit", lambda *a, **k: None)

    ns = _ns()
    ns.dashboard = True
    assert server_cmds._serve_started(_StartedManager(), ns, None, "/m", {}, object()) == 0
    assert apps[0].applied == ["overview"]
