"""看板偏好读写：``config.yaml`` 的 ``ui.dashboard`` 是唯一真相。

这些用例盯的是一个真实踩过的坑：``get_ui_preferences()`` 把刷新间隔与历史长度
放在 ``prefs["dashboard"]`` 里，而看板读的是 ``prefs`` 顶层 —— 配置写了不生效，
而且不报错。所以既测「配置能生效」，也测「命令行能覆盖配置」和「退出时写回」。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sgl_cli.config.manager import ConfigManager
from sgl_cli.ui.dashboard.app import DashboardApp


def _config(tmp_path: Path, **overrides: Any) -> ConfigManager:
    config = ConfigManager(config_dir=tmp_path / "cfg")
    for path, value in overrides.items():
        config.set(path, value)
    return config


def test_refresh_ms_comes_from_dashboard_block(tmp_path: Path, registry, handle) -> None:
    config = _config(tmp_path, **{"ui.dashboard.refresh_ms": 420})
    app = DashboardApp(handle, config=config, registry=registry)

    assert app.refresh_ms == 420
    assert app.collector.interval == 0.42  # 采集线程跟的是同一个值


def test_history_length_comes_from_dashboard_block(tmp_path: Path, registry, handle) -> None:
    config = _config(tmp_path, **{"ui.dashboard.history_length": 90})
    app = DashboardApp(handle, config=config, registry=registry)

    assert app.collector.history.history_length == 90


def test_defaults_apply_when_config_is_silent(tmp_path: Path, registry, handle) -> None:
    app = DashboardApp(handle, config=_config(tmp_path), registry=registry)

    assert app.refresh_ms == 1000
    assert app.collector.history.history_length == 600


def test_command_line_overrides_config(tmp_path: Path, registry, handle) -> None:
    """命令行是临时意图，配置是长期意图，前者赢。"""
    config = _config(
        tmp_path, **{"ui.dashboard.refresh_ms": 420, "ui.dashboard.history_length": 90}
    )
    app = DashboardApp(handle, config=config, registry=registry, refresh_ms=250, history_length=30)

    assert app.refresh_ms == 250
    assert app.collector.history.history_length == 30


def test_pane_visibility_restored_from_config(tmp_path: Path, registry, handle) -> None:
    config = _config(
        tmp_path,
        **{"ui.dashboard.panes": {"gpu": {"enabled": False}, "latency": {"enabled": False}}},
    )
    app = DashboardApp(handle, config=config, registry=registry)

    # overview 六个默认关，不算配置恢复；这里只钉配置关掉的两个
    assert set(app.registry.disabled_ids()) == {
        "gpu",
        "latency",
        "overview_header",
        "decode",
        "prefill",
        "resources",
        "session_latency",
        "recent_requests",
    }
    assert app.registry.is_enabled("session")


def test_pane_cell_override_restored(tmp_path: Path, registry, handle) -> None:
    config = _config(
        tmp_path,
        **{"ui.dashboard.panes": {"logs": {"enabled": True, "cell": [2, 0, 3]}}},
    )
    app = DashboardApp(handle, config=config, registry=registry)

    cell = app.registry.plan_layout(width=160).cell("logs")
    assert cell is not None and (cell.column, cell.row, cell.weight) == (2, 0, 3)


def test_unknown_pane_in_prefs_is_ignored(tmp_path: Path, registry, handle) -> None:
    """旧版本存的偏好里有已删除的窗口时，不该炸也不该占位置。"""
    config = _config(
        tmp_path,
        **{"ui.dashboard.panes": {"time_machine": {"enabled": True}, "gpu": {"enabled": False}}},
    )
    app = DashboardApp(handle, config=config, registry=registry)

    assert "time_machine" not in app.registry.ids()
    assert not app.registry.is_enabled("gpu")


def test_persist_prefs_round_trips_through_disk(tmp_path: Path, registry, handle) -> None:
    config = _config(tmp_path)
    app = DashboardApp(handle, config=config, registry=registry)

    assert app.show_only(["session", "logs"]) == ["session", "logs"]
    app.persist_prefs()

    reopened = ConfigManager(config_dir=tmp_path / "cfg")
    stored = reopened.get("ui.dashboard.panes") or {}
    # 只写偏离默认的项：session / logs 默认可见，不该占配置
    assert "session" not in stored
    assert "logs" not in stored
    assert stored["gpu"]["enabled"] is False

    # 用同一份配置重建看板，窗口开关保持一致
    fresh = DashboardApp(handle, config=reopened, registry=registry)
    assert not fresh.registry.is_enabled("gpu")
    assert fresh.registry.is_enabled("logs")


def test_persist_prefs_does_not_pin_default_layout(tmp_path: Path, registry, handle) -> None:
    """默认布局不该被写进配置。

    以前每次退出都把当帧的格子坐标写回 ``ui.dashboard.panes`` —— 之后默认布局
    怎么改都压不过旧坐标（真机上「告警还是独占一行」就是这么复发的）。
    """
    app = DashboardApp(handle, config=_config(tmp_path), registry=registry)
    app.persist_prefs()

    reopened = ConfigManager(config_dir=tmp_path / "cfg")
    assert not (reopened.get("ui.dashboard.panes") or {})


def test_persist_prefs_survives_unwritable_config(tmp_path: Path, registry, handle) -> None:
    """配置目录写不了（只读挂载、网络盘断了）时，退出不能 traceback。"""
    config = _config(tmp_path)
    app = DashboardApp(handle, config=config, registry=registry)

    def _boom(*_a: object, **_k: object) -> None:
        raise OSError("read-only filesystem")

    config.set = _boom  # type: ignore[method-assign]
    app.persist_prefs()  # 不应该抛
