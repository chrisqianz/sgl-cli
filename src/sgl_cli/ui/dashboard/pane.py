"""Pane 契约：一个小窗口的全部声明。

看板的可扩展性全压在这一个文件上（ADR-3）：新增一个小窗口 = 写一个 ``render(ctx)`` 函数
+ 注册一个 :class:`PaneSpec`，不碰 ``app.py``。``app.py`` 只认 ``spec.id`` / ``spec.title()``
/ ``spec.render(ctx)`` / ``spec.keys``，其余字段都是给布局与菜单用的元数据。

:class:`RenderContext` 是 pane 与外部世界的唯一接口：它拿到的是 collector 的**同一帧**
（``frame`` 帧号在一次重绘内不变），因此多个 pane 之间不会出现数据错位。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from rich.text import Text

from ...i18n import t
from ...metrics.history import MetricHistory
from ...metrics.snapshot import UNAVAILABLE

if TYPE_CHECKING:  # pragma: no cover - 仅类型标注，避免渲染层拉起进程管理
    from ...config.manager import ConfigManager
    from ...server.manager import ServerHandle

# render() 的返回物：rich 能打印的任何东西（Text / Panel / Table / Group / str）
Renderable = Any

REFRESH_FRAME = "frame"  # 每帧重绘
REFRESH_SLOW = "slow"  # 只在慢帧重绘（如需要额外 HTTP 请求的 pane）


@dataclass
class RenderContext:
    """一次重绘内所有 pane 共享的只读上下文。

    Attributes:
        frame: collector 的帧号；同一次重绘中所有 pane 看到同一个值。
        now: 本次重绘的时间戳（秒），用于相对时间显示。
        width/height: 终端尺寸，pane 可据此决定精简或铺开。
        focused: 当前焦点是否在本 pane 上（决定是否显示活动态边框）。
        handle: 运行中的服务端句柄；``None`` 表示已停止。
        frame_data: collector 最新一帧的原始 dict（键见 :meth:`ServerHandle.poll`）。
        history: 指标环形缓冲，画趋势用。
        paused: 是否处于暂停状态（用于显示"数据已冻结"）。
    """

    frame: int = 0
    now: float = 0.0
    width: int = 100
    height: int = 30
    focused: bool = False
    handle: ServerHandle | None = None
    frame_data: dict[str, Any] = field(default_factory=dict)
    history: MetricHistory = field(default_factory=MetricHistory)
    config: ConfigManager | None = None
    prefs: dict[str, Any] = field(default_factory=dict)
    paused: bool = False

    # ---- 便捷访问 ----

    @property
    def compact(self) -> bool:
        """窄终端：pane 应当收起次要指标。"""
        return self.width < 110

    def get(self, key: str, default: Any = None) -> Any:
        """取本帧的某个键（``loads`` / ``prometheus`` / ``gpu`` / ``events`` / ``sessions``）。"""
        return self.frame_data.get(key, default)

    def series(self, name: str, n: int = 0) -> list[float]:
        return self.history.values(name)[-n:] if n else self.history.values(name)

    def latest(self, name: str) -> float | None:
        return self.history.latest(name)

    def rate(self, name: str, span: float = 10.0) -> float | None:
        return self.history.rate(name, span)

    # ---- 格式化 ----

    def fmt(
        self,
        value: Any,
        *,
        digits: int = 1,
        suffix: str = "",
        none: str = UNAVAILABLE,
    ) -> str:
        """统一数值格式化：``None``/NaN → ``—``，其余按位数四舍五入并带单位。"""
        if value is None:
            return none
        if isinstance(value, bool):
            return t("common.yes") if value else t("common.no")
        if isinstance(value, (int,)):
            return f"{value:,}{suffix}"
        try:
            number = float(value)
        except (TypeError, ValueError):
            return str(value)
        if number != number:  # NaN
            return none
        if abs(number) >= 10000:
            return f"{number:,.0f}{suffix}"
        return f"{number:.{digits}f}{suffix}"

    def pct(self, value: Any, *, digits: int = 0) -> str:
        """0-1 比例 → 百分比；已经是百分数（>1.5）直接当百分数用。"""
        if value is None:
            return UNAVAILABLE
        try:
            number = float(value)
        except (TypeError, ValueError):
            return UNAVAILABLE
        scaled = number * 100 if number <= 1.5 else number
        return f"{scaled:.{digits}f}%"

    def age(self, timestamp: float | None) -> str:
        """相对时间（``3s`` / ``2m14s`` / ``1h05m``）。"""
        if not timestamp:
            return UNAVAILABLE
        seconds = max(0, int(self.now - timestamp))
        if seconds < 60:
            return f"{seconds}s"
        if seconds < 3600:
            return f"{seconds // 60}m{seconds % 60:02d}s"
        return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


@dataclass
class PaneAction:
    """pane 内的一个快捷键说明（用于右上角提示与帮助浮层）。"""

    key: str
    label_key: str
    description_key: str = ""

    def label(self) -> str:
        return t(self.label_key)

    def description(self) -> str:
        return t(self.description_key) if self.description_key else ""


@dataclass
class PaneSpec:
    """一个小窗口的声明式描述。

    Attributes:
        id: 稳定标识，用于偏好持久化与 :class:`FocusRing`（如 ``"kv_cache"``）。
        title_key: i18n key（如 ``"pane.kv_cache.title"``）。
        render: ``(RenderContext) -> rich 可渲染对象``。**不得抛异常**；
            拿到的数据可能全是 ``None``，此时应渲染 ``—`` 而不是崩。
        keys: 本 pane 的快捷键 → 动作名（由 app 的 dispatcher 解释）。
        refresh: :data:`REFRESH_FRAME` 或 :data:`REFRESH_SLOW`。
        min_width/min_height: 空间不足时优先隐藏不满足的 pane（而不是挤压）。
        max_height: 可扩展行的高度上限；None 表示不限制（固定内容卡可设上限避免大窗拉高）。
        enabled_by_default: 初始是否可见。
        order: 同组内的排序权重，小者靠前。
        group: 菜单分组（``core`` / ``perf`` / ``infra`` / ``ops``）。
    """

    id: str
    title_key: str
    render: Callable[[RenderContext], Renderable]
    keys: dict[str, str] = field(default_factory=dict)
    refresh: str = REFRESH_FRAME
    min_width: int = 26
    min_height: int = 5
    max_height: int | None = None
    enabled_by_default: bool = True
    order: int = 100
    group: str = "core"

    def title(self) -> str:
        return t(self.title_key)

    def actions(self) -> list[PaneAction]:
        return [
            PaneAction(key=key, label_key=f"pane.key.{name}")
            for key, name in sorted(self.keys.items())
        ]

    def hint(self) -> Text:
        """右上角的一行快捷键提示（``[f]ilter · [c]lear``）。"""
        parts = " · ".join(f"[{key}]" for key in sorted(self.keys))
        return Text(parts, style="dim")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title(),
            "title_key": self.title_key,
            "group": self.group,
            "order": self.order,
            "refresh": self.refresh,
            "min_width": self.min_width,
            "min_height": self.min_height,
            "max_height": self.max_height,
            "enabled": self.enabled_by_default,
            "keys": dict(self.keys),
        }
