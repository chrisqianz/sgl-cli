"""内置小窗口清单。

新增一个窗口只需三步：在 :mod:`~sgl_cli.ui.dashboard.panes.load` /
:mod:`~sgl_cli.ui.dashboard.panes.perf` / :mod:`~sgl_cli.ui.dashboard.panes.logs`
（或新建一个模块）里写 ``render(ctx)``，在这里加一条 :class:`PaneSpec`，
并在 ``registry.DEFAULT_CELLS`` 里给它一个格子。``app.py`` 不需要改。
"""

from __future__ import annotations

from ..pane import PaneSpec
from ..registry import PaneRegistry
from . import alerts, load, logs, perf

# (id, title_key, render, group, order, min_width, min_height, keys)
_SPECS: tuple[tuple[str, str, object, str, int, int, int, dict[str, str]], ...] = (
    ("alerts", "pane.alerts", alerts.render_alerts, "ops", 5, 24, 4, {}),
    ("session", "pane.session", load.render_session, "core", 10, 34, 7, {}),
    ("concurrency", "pane.concurrency", load.render_concurrency, "core", 20, 26, 6, {}),
    ("throughput", "pane.throughput", perf.render_throughput, "perf", 30, 30, 6, {}),
    ("kv_cache", "pane.kv_cache", perf.render_kv_cache, "perf", 40, 26, 6, {}),
    ("gpu", "pane.gpu", perf.render_gpu, "infra", 50, 26, 6, {}),
    ("scheduler", "pane.scheduler", load.render_scheduler, "core", 60, 28, 6, {}),
    (
        "logs",
        "pane.logs",
        logs.render_logs,
        "ops",
        70,
        40,
        8,
        {
            "j": "scroll_down",
            "k": "scroll_up",
            "g": "scroll_top",
            "G": "scroll_bottom",
            "f": "freeze",
            "/": "filter",
            "c": "clear",
        },
    ),
    ("latency", "pane.latency", perf.render_latency, "perf", 80, 30, 6, {}),
)


def build_default_panes() -> list[PaneSpec]:
    """构造内置 pane 声明（不注册，便于测试与替换注册表）。"""
    return [
        PaneSpec(
            id=pane_id,
            title_key=title_key,
            render=render,  # type: ignore[arg-type]
            keys=dict(keys),
            group=group,
            order=order,
            min_width=min_width,
            min_height=min_height,
        )
        for (pane_id, title_key, render, group, order, min_width, min_height, keys) in _SPECS
    ]


def register_default_panes(registry: PaneRegistry) -> int:
    """把内置 pane 装进注册表，返回注册数量。

    单个 pane 构造失败不应该让整个看板起不来，因此逐个 try；坏掉的那个会在
    ``v``（崩溃视图）里显示，而不是静默消失。
    """
    import logging

    logger = logging.getLogger(__name__)
    count = 0
    for spec in build_default_panes():
        try:
            registry.register(spec, replace=True)
            count += 1
        except Exception as exc:  # noqa: BLE001 - 一个 pane 坏掉不该拖垮看板
            logger.warning("pane %s failed to register: %s", spec.id, exc)
    return count


__all__ = ["build_default_panes", "register_default_panes"]
