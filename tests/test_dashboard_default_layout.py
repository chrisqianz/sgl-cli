"""看板默认布局：无 ``--layout`` 且无已存窗口偏好时默认 overview。"""

from __future__ import annotations

import argparse
from typing import Any

import pytest

from sgl_cli.cli.commands import server_cmds

_FAKE_PREFS: dict[str, Any] = {}


class _FakeApp:
    def __init__(self, handle: Any, **_kwargs: Any) -> None:
        self.handle = handle
        self.dashboard_prefs: dict[str, Any] = _FAKE_PREFS
        self.applied: list[str] = []

    def apply_layout_preset(self, name: str) -> bool:
        self.applied.append(name)
        return True

    def show_only(self, pane_ids: Any) -> list[str]:
        return list(pane_ids)

    def run(self) -> int:
        return 0


@pytest.fixture
def fake_app(monkeypatch: pytest.MonkeyPatch) -> list[_FakeApp]:
    created: list[_FakeApp] = []

    def _make(handle: Any, **kwargs: Any) -> _FakeApp:
        app = _FakeApp(handle, **kwargs)
        created.append(app)
        return app

    monkeypatch.setattr("sgl_cli.ui.dashboard.DashboardApp", _make)
    monkeypatch.setattr(server_cmds, "_resolve_target", lambda *_a, **_k: object())
    monkeypatch.setattr(server_cmds, "get_server_manager", lambda: object())
    monkeypatch.setattr(server_cmds, "get_config", lambda: object())
    return created


def _args(**overrides: Any) -> argparse.Namespace:
    base: dict[str, Any] = {
        "layout": None,
        "pane": None,
        "refresh_ms": None,
        "history": None,
        "once": False,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def test_no_layout_no_saved_prefs_defaults_to_overview(fake_app: list[_FakeApp]) -> None:
    _FAKE_PREFS.clear()
    assert server_cmds.cmd_dashboard(_args()) == 0
    assert fake_app[0].applied == ["overview"]


def test_saved_pane_prefs_do_not_block_default(fake_app: list[_FakeApp]) -> None:
    # 已存 panes（overview 与网格 pane 同时启用）不能挡住默认 overview：
    # 两套格子撞行时 plan_layout 会把 overview pane 裁掉。
    _FAKE_PREFS.clear()
    _FAKE_PREFS["panes"] = {"decode": {"enabled": True}}
    assert server_cmds.cmd_dashboard(_args()) == 0
    assert fake_app[0].applied == ["overview"]


def test_explicit_layout_wins(fake_app: list[_FakeApp]) -> None:
    _FAKE_PREFS.clear()
    assert server_cmds.cmd_dashboard(_args(layout="grid")) == 0
    assert fake_app[0].applied == ["grid"]
