"""可复用展示组件：面板外壳、状态胶囊、键位提示条。

看板里的每个面板都由 :class:`Pane` 渲染，外壳样式统一在这里定义，避免
九个面板各写各的边框颜色（DESIGN §5.1）。
"""

from __future__ import annotations

from rich.align import Align
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ..i18n import t
from .common import console

ACCENT = "bright_cyan"
ACCENT_DIM = "cyan"
MUTED = "dim"
PANEL_BORDER = "bright_black"
PANEL_BORDER_FOCUS = "bright_cyan"


def title_text(main: str, *, count: str | None = None, style: str = ACCENT) -> Text:
    """面板标题：``会话 · 活跃  12``，数字右对齐到标题尾部。"""
    text = Text(main, style=f"bold {style}")
    if count is not None:
        text.append(f"  {count}", style="bold white")
    return text


def status_pill(
    status: str,
    *,
    ok_words=("running", "ok", "healthy"),
    bad_words=("error", "failed", "dead", "crashed", "unreachable"),
) -> Text:
    """状态胶囊：``[● running]``。未知状态用 dim，不当成错误。"""
    key = (status or "").lower()
    if key in ok_words:
        return Text(f"● {status}", style="bold green")
    if key in bad_words:
        return Text(f"● {status}", style="bold red")
    if not key or key == "unknown":
        return Text("● unknown", style="dim")
    return Text(f"● {status}", style="bold yellow")


def key_hint(pairs: list[tuple[str, str]], *, sep: str = "  ") -> Text:
    """键位提示：``[q] 退出  [Tab] 换焦点  [/] 过滤``。"""
    text = Text()
    for i, (key, label) in enumerate(pairs):
        if i:
            text.append(sep, style=MUTED)
        text.append(f"[{key}]", style=f"bold {ACCENT}")
        text.append(" ", style=MUTED)
        text.append(label, style=MUTED)
    return text


def pane_frame(
    body,
    *,
    title: str,
    subtitle: str | None = None,
    focused: bool = False,
    degraded: bool = False,
    height: int | None = None,
    style: str | None = None,
) -> Panel:
    """统一面板外壳。

    Args:
        body: 任意 renderable。
        title: 面板标题（已翻译的字符串）。
        subtitle: 右上角说明，通常放"数据来源 / 新鲜度"。
        focused: 焦点面板用亮青边框 + 反白标题。
        degraded: 该面板的数据源已退化（如日志解析），边框转黄以提示可信度。
        height: 固定高度；``None`` 时由布局按比例分配。
    """
    border = PANEL_BORDER_FOCUS if focused else ("yellow" if degraded else PANEL_BORDER)
    title_text_obj = Text(title, style=f"bold {'black on bright_cyan' if focused else ACCENT}")
    if subtitle:
        title_text_obj.append(f"  {subtitle}", style=MUTED)
    return Panel(
        body,
        # 对齐交给 Panel 自己的 ``title_align``（它要的是 str|Text，不是 Align 对象）；
        # 左右边距由下面的 ``padding`` 提供。
        title=title_text_obj,
        title_align="left",
        border_style=border,
        padding=(0, 1),
        height=height,
        style=style or "",
    )


def kv_block(
    rows: list[tuple[str, object]], *, key_style: str = MUTED, value_style: str = ""
) -> Group:
    """两列键值块（不使用 Table，以省下列边框字符，窄面板更省字宽）。"""
    if not rows:
        return Group(Text(t("common.no_data"), style="dim"))
    width = max(len(str(k)) for k, _ in rows) if rows else 0
    lines = []
    for key, value in rows:
        line = Text()
        line.append(f"{str(key):<{width}}", style=key_style)
        line.append("  ")
        line.append(str(value), style=value_style or "white")
        lines.append(line)
    return Group(*lines)


def empty_hint(message: str | None = None) -> Panel:
    """面板无数据时的占位，须说明"为什么没有"而不是留白。"""
    msg = message or t("dashboard.no_data")
    return Panel(
        Align.center(Text(msg, style="dim"), vertical="middle"),
        border_style=PANEL_BORDER,
        padding=(0, 1),
    )


def mini_table(
    headers: list[str], rows: list[list[object]], *, highlight: str | None = None
) -> Table:
    """面板内的小表格：无边框、紧凑、等宽数字。"""
    table = Table(
        show_header=True,
        show_edge=False,
        show_lines=False,
        pad_edge=False,
        box=None,
        header_style=f"bold {MUTED}",
        expand=True,
    )
    for header in headers:
        # 窄格子宁可省略号截断，也不要折行 —— 折行会把一行会话占成两行，
        # 表头也会被拆成「会话 / ID」两截（真机上看着像错位）。
        table.add_column(header, justify="left", overflow="ellipsis", no_wrap=True)
    for row in rows:
        cells = []
        for cell in row:
            text = str(cell)
            style = ""
            if highlight is not None and text == highlight:
                style = f"bold {ACCENT}"
            cells.append(Text(text, style=style))
        table.add_row(*cells)
    return table


def section_header(text: str) -> Panel:
    """独立页面（非看板）里的小节标题。"""
    return Panel(
        Text(text, style=f"bold {ACCENT}"),
        border_style=PANEL_BORDER,
        padding=(0, 1),
        expand=True,
    )


def info_line(label: str, value: object, *, ok: bool | None = None) -> Text:
    """``模型路径            /models/Qwen3-32B`` 一行，ok 决定 ✓/✗ 前缀。"""
    line = Text()
    if ok is True:
        line.append("✓ ", style="green")
    elif ok is False:
        line.append("✗ ", style="red")
    else:
        line.append("· ", style=MUTED)
    line.append(f"{label:<22}", style=MUTED)
    line.append(str(value), style="white")
    return line


def print_success(message: str) -> None:
    console.print(f"[green]✓[/green] {message}")


def print_error(message: str, hint: str | None = None) -> None:
    console.print(f"[red]✗[/red] {message}", style="red")
    if hint:
        console.print(f"  [dim]{hint}[/dim]")


def print_warning(message: str) -> None:
    console.print(f"[yellow]![/yellow] {message}", style="yellow")


def print_info(message: str) -> None:
    console.print(f"[cyan]·[/cyan] {message}")
