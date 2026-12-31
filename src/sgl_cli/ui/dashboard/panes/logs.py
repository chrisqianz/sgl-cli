"""日志小窗口：引擎原始输出 + 批次事件高亮 + 冻结/过滤。

这是看板上唯一"会一直长"的窗口，所以它的取舍最多：
- 只渲染终端放得下的最后 N 行（缓冲里有 2000 行，画 2000 行既没用又卡）；
- ``j/k/g/G`` 滚动时**不**跟随新行，否则用户正读的那行会被顶走；
- ``f`` 冻结后走 :meth:`LogBuffer.freeze` 的快照，采集线程继续收但画面不动。
"""

from __future__ import annotations

from typing import Any

from rich.console import Group
from rich.text import Text

from ....i18n import t
from ....server.logs import is_access_log
from ...components import empty_hint, title_text
from ..pane import RenderContext

# 日志级别 → rich 样式。未知级别按 info 处理，不猜。
_LEVEL_STYLE = {
    "error": "bold red",
    "warning": "yellow",
    "warn": "yellow",
    "fatal": "bold red",
    "critical": "bold red",
    "debug": "dim",
    "info": "",
}
# 批次事件行值得跳色，方便在滚动流里抓节律
_EVENT_STYLE = "bright_cyan"
_ROWS_RESERVE = 4


def _style_for(entry: Any) -> str:
    if getattr(entry, "is_event", False):
        return _EVENT_STYLE
    return _LEVEL_STYLE.get(str(getattr(entry, "level", "info")).lower(), "")


def _visible_rows(ctx: RenderContext) -> int:
    """可画行数 = 面板高度减去边框/标题/页脚，并留最小可读值。"""
    return max(3, int(ctx.height) - _ROWS_RESERVE)


def _entries(ctx: RenderContext, needle: str) -> list[Any]:
    """按过滤条件取日志行（冻结态取冻结快照）。"""
    handle = ctx.handle
    buffer = getattr(handle, "logs", None) if handle is not None else None
    if buffer is None:
        return []
    limit = _visible_rows(ctx) + max(0, int(ctx.prefs.get("_scroll", 0) or 0))
    try:
        if getattr(buffer, "paused", False):
            lines = list(getattr(buffer, "_frozen", []) or [])
            if needle:
                lowered = needle.lower()
                lines = [e for e in lines if lowered in e.raw.lower()]
            else:
                lines = [e for e in lines if not is_access_log(e.raw)]
            return lines[-limit:]
        lines = buffer.filter(needle or None, limit=limit if needle else None)
        if not needle:
            # 每秒轮询一次 /ready 刷出的 uvicorn 访问行（503 洪泛）默认不画；
            # 输过滤词时照常命中，排查 503 仍可搜。
            lines = [e for e in lines if not is_access_log(e.raw)][-limit:]
        return lines
    except Exception as exc:  # noqa: BLE001 - 渲染层永不允许抛出
        from rich.text import Text as _T

        return [_FallbackLine(_T(f"log view failed: {type(exc).__name__}: {exc}", style="red"))]


class _FallbackLine:
    """给渲染层用的假日志行（出错时也要有东西可画）。"""

    def __init__(self, text: Any) -> None:
        self._text = text
        self.raw = str(text)
        self.level = "error"
        self.is_event = False
        self.event = {}

    def stamp(self) -> str:
        return "--:--:--"

    def text(self) -> str:
        return self.raw


def _empty_message(handle: Any) -> str:
    """说清“为什么没日得”，而不是留一个空框。

    远端句柄的日志只能尾读文件（SGLang 无 ``/logs`` 接口）：没给路径或读不动都要
    当场告知，否则用户只会以为服务端没流量。
    """
    error = getattr(handle, "log_error", None)
    if error:
        return t("pane.logs_tail_failed", error=error)
    if getattr(handle, "log_file", "unset") is None:
        return t("pane.logs_no_source")
    return t("dashboard.no_data")


def render_logs(ctx: RenderContext) -> Any:
    """日志窗口主体。"""
    needle = str(ctx.prefs.get("_filter", "") or "")
    scroll = max(0, int(ctx.prefs.get("_scroll", 0) or 0))
    entries = _entries(ctx, needle)
    handle = ctx.handle
    buffer = getattr(handle, "logs", None) if handle is not None else None
    frozen = bool(getattr(buffer, "paused", False)) if buffer is not None else False

    header = title_text(t("pane.logs"))
    body = Text()
    if not entries:
        message = t("log.no_match") if needle else _empty_message(handle)
        return Group(header, empty_hint(message))

    # 滚动：scroll>0 时从末尾往前推 scroll 行，并停止跟随最新行
    if scroll:
        entries = entries[: max(1, len(entries) - scroll)]

    for entry in entries:
        stamp = entry.stamp() if hasattr(entry, "stamp") else ""
        line = Text()
        line.append(f"{stamp} ", style="dim")
        level = str(getattr(entry, "level", "info"))
        prefix = len(stamp) + 1
        if level and level != "info":
            line.append(f"{level[:4]:<4} ", style=_LEVEL_STYLE.get(level.lower(), "dim"))
            prefix += 5
        text = entry.text() if hasattr(entry, "text") else str(getattr(entry, "raw", ""))
        # 必须按“面板可用宽 - 前缀”截断，否则 rich 会自己折行，一条日志占两行，
        # 面板一下少一半可读行数。
        available = max(12, ctx.width - 2 - prefix)
        shown = text if len(text) <= available else text[: available - 1] + "…"
        line.append(shown, style=_style_for(entry))
        body.append_text(line)
        body.append("\n")

    footer = Text()
    total = len(buffer) if buffer is not None else 0
    if frozen:
        footer.append(f"[{t('log.paused')}] ", style="bold yellow")
    else:
        footer.append(f"[{t('log.live')}] ", style="green")
    footer.append(f"{len(entries)}/{total}", style="dim")
    if needle:
        footer.append(f"  {t('log.filter')}={needle}", style="cyan")
    if scroll:
        footer.append(f"  ↑{scroll}", style="dim")
    return Group(header, body, footer)
