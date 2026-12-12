"""多窗口看板（ADR-1/2/3）：Collector 线程 + 帧版本 + Pane 注册表 + 焦点环。

入口是 :class:`DashboardApp`（``app.py``）。子包 ``panes`` 里每个小窗口是一个声明式
:class:`~sgl_cli.ui.dashboard.pane.PaneSpec`，由注册表按 ``default_layout`` 摆放。
"""

from .app import LAYOUT_PRESETS, DashboardApp
from .pane import PaneAction, PaneSpec, RenderContext
from .registry import PaneRegistry, get_registry

__all__ = [
    "DashboardApp",
    "LAYOUT_PRESETS",
    "PaneSpec",
    "RenderContext",
    "PaneAction",
    "PaneRegistry",
    "get_registry",
]
