"""内置小窗口清单。

新增一个窗口只需三步：在 :mod:`~sgl_cli.ui.dashboard.panes.load` /
:mod:`~sgl_cli.ui.dashboard.panes.perf` / :mod:`~sgl_cli.ui.dashboard.panes.logs`
（或新建一个模块）里写 ``render(ctx)``，在这里加一条 :class:`PaneSpec`，
并在 ``registry.DEFAULT_CELLS`` 里给它一个格子。``app.py`` 不需要改。
"""

from __future__ import annotations

from ..pane import PaneSpec
from ..registry import PaneRegistry
from . import alerts, load, logs, overview, perf

# (id, title_key, render, group, order, min_width, min_height, keys, enabled_by_default)
_SPECS: tuple[tuple[str, str, object, str, int, int, int, dict[str, str], bool], ...] = (
    ("alerts", "pane.alerts", alerts.render_alerts, "ops", 5, 24, 4, {}, True),
    ("session", "pane.session", load.render_session, "core", 10, 34, 7, {}, True),
    ("concurrency", "pane.concurrency", load.render_concurrency, "core", 20, 26, 6, {}, True),
    ("throughput", "pane.throughput", perf.render_throughput, "perf", 30, 30, 6, {}, True),
    ("kv_cache", "pane.kv_cache", perf.render_kv_cache, "perf", 40, 26, 6, {}, True),
    ("gpu", "pane.gpu", perf.render_gpu, "infra", 50, 26, 6, {}, True),
    ("scheduler", "pane.scheduler", load.render_scheduler, "core", 60, 28, 6, {}, True),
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
        True,
    ),
    ("latency", "pane.latency", perf.render_latency, "perf", 80, 30, 6, {}, True),
    # overview 预设专属：默认不启用（register 时按 enabled_by_default 落 _enabled），
    # 只有 ``--layout overview`` / 菜单预设才开，避免默认网格多出 6 个窗口。
    # min_height 含 Panel 两行边框：内容行 = min_height − 2。顶栏三行内容
    # （标题 / 模型 / KV）需要 5；吞吐卡标题+大数字+最少两行折线需要 6。
    # max_height 让固定内容卡在大窗不拉高，可扩展的折线/请求表吸收多余高度。
    # 最近请求在矮窗先保 1 行数据（标题+表头+1 行 = 5），在够高时再放脚注。
    (
        "overview_header",
        "pane.overview_header",
        overview.render_overview_header,
        "core",
        90,
        40,
        5,
        {},
        False,
    ),
    ("decode", "pane.decode_throughput", overview.render_decode, "perf", 91, 30, 6, {}, False),
    ("prefill", "pane.prefill_throughput", overview.render_prefill, "perf", 92, 30, 6, {}, False),
    ("resources", "pane.resources", overview.render_resources, "infra", 93, 30, 6, {}, False),
    (
        "session_latency",
        "pane.session_latency",
        overview.render_session_latency,
        "core",
        94,
        30,
        8,
        {},
        False,
    ),
    (
        "recent_requests",
        "pane.recent_requests",
        overview.render_recent_requests,
        "ops",
        95,
        40,
        5,
        {},
        False,
    ),
)

# overview 面板高度上限：固定卡片紧凑，折线与请求表按可用高度扩展。
OVERVIEW_MAX_HEIGHTS: dict[str, int] = {
    "overview_header": 5,
    "decode": 12,
    "prefill": 12,
    "resources": 6,
    "session_latency": 8,
    "recent_requests": 31,
}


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
            max_height=OVERVIEW_MAX_HEIGHTS.get(pane_id),
            enabled_by_default=enabled,
        )
        for (
            pane_id,
            title_key,
            render,
            group,
            order,
            min_width,
            min_height,
            keys,
            enabled,
        ) in _SPECS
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
