"""终端图表原语：sparkline、条形图、水位条。

纯函数、无 IO，便于单测（DESIGN §9）。所有函数遇 ``None`` / 空序列都要返回
可渲染的占位而不是抛异常 —— 面板随时可能拿到尚未就绪的数据源。
"""

from __future__ import annotations

from typing import Sequence

from rich.text import Text

# braille 点阵，从低到高八档
SPARK_CHARS = "▁▂▃▄▅▆▇█"
# 方块五档，用于条形图（宽度可控、对齐更整齐）
BAR_CHARS = "▏▎▍▌▋▊▉█"
EMPTY_SPARK = " "


def sparkline(
    values: Sequence[float],
    *,
    width: int = 20,
    style: str = "cyan",
    absolute: bool = False,
) -> Text:
    """把时序数值画成 braille 迷你折线。

    Args:
        values: 原始时序（可含 None 之外的任意数字）。
        width: 输出的字符宽度；超出则取最近 ``width`` 个点。
        style: rich 样式名。
        absolute: True 时以 0 为下界（吞吐类指标不该被自身最小值"拉平"）。

    Returns:
        :class:`rich.text.Text`；无数据时返回 dim 的 ``·`` 占位。
    """
    data = [float(v) for v in values if v is not None]
    if not data:
        return Text("·" * max(1, min(width, 8)), style="dim")

    if len(data) > width:
        data = data[-width:]

    lo = 0.0 if absolute else min(data)
    hi = max(data)
    span = hi - lo

    if span <= 1e-12:
        # 全程恒定：用中间档画一条平线，比全 0 档更容易看出"这是稳定而非无数据"
        char = SPARK_CHARS[len(SPARK_CHARS) // 2] if hi > 0 else SPARK_CHARS[0]
        return Text(char * len(data), style=style)

    cells = []
    for value in data:
        idx = int((value - lo) / span * (len(SPARK_CHARS) - 1))
        cells.append(SPARK_CHARS[max(0, min(len(SPARK_CHARS) - 1, idx))])
    return Text("".join(cells), style=style)


# braille 点位 → Unicode 位掩码：按子行自下而上（0=底行）× 点列（0=左、1=右）
_BRAILLE_BITS = ((0x40, 0x80), (0x04, 0x20), (0x02, 0x10), (0x01, 0x08))


def braille_chart(
    values: Sequence[float],
    *,
    width: int = 20,
    height: int = 3,
    style: str = "cyan",
    absolute: bool = False,
) -> Text:
    """把时序画成多行 braille 折线（每字符 2 点列 × 4 子行）。

    与单行 ``sparkline`` 的方块档不同：点阵能画出斜线和峰形，
    全 0 底 + 尖峰的吞吐序列看起来是曲线而不是几根孤立的柱子。
    相邻两点之间在当前点列内补竖线段，避免折线断成散点。
    ``width`` 按点列计，输出字符宽为 ``ceil(len / 2)``。

    Returns:
        :class:`rich.text.Text`，``height`` 行；无数据返回 dim 的 ``·`` 占位。
    """
    data = [float(v) for v in values if v is not None]
    if not data:
        return Text("·" * max(1, min(width, 8)), style="dim")
    if len(data) > width:
        data = data[-width:]
    elif len(data) < width:
        # 短序列拉满整宽：线性插值补点，尖峰变成斜坡而不是贴在左边的孤峰。
        # 不拉伸时图表只占面板左 1/3，右半边永远空着（真机反馈「没有曲线」）。
        stretched = []
        for i in range(width):
            pos = i * (len(data) - 1) / max(1, width - 1)
            lo_i, frac = int(pos), pos - int(pos)
            hi_i = min(lo_i + 1, len(data) - 1)
            stretched.append(data[lo_i] * (1.0 - frac) + data[hi_i] * frac)
        data = stretched
    height = max(1, height)
    lo = 0.0 if absolute else min(data)
    hi = max(data)
    span = hi - lo
    top = height * 4 - 1  # 0=底，top=顶

    def _level(value: float) -> int:
        if span <= 1e-12:
            return top // 2 if hi > 0 else 0
        return max(0, min(top, int(round((value - lo) / span * top))))

    levels_of = [_level(v) for v in data]
    # 掩码键为 (字符行 0=顶, 字符列)；一个点列 = 字符内的左/右点
    masks: dict[tuple[int, int], int] = {}

    def _plot(dot_col: int, level: int) -> None:
        key = (height - 1 - level // 4, dot_col // 2)
        masks[key] = masks.get(key, 0) | _BRAILLE_BITS[level % 4][dot_col % 2]

    for dot_col, level in enumerate(levels_of):
        _plot(dot_col, level)
        if dot_col + 1 < len(levels_of):
            for between in range(
                min(level, levels_of[dot_col + 1]), max(level, levels_of[dot_col + 1]) + 1
            ):
                _plot(dot_col, between)
    char_cols = (len(data) + 1) // 2
    lines = [
        "".join(
            chr(0x2800 + masks.get((row, col), 0)) if masks.get((row, col)) else " "
            for col in range(char_cols)
        ).rstrip()
        or " "
        for row in range(height)
    ]
    return Text("\n".join(lines), style=style)


def bar(
    ratio: float | None,
    *,
    width: int = 10,
    style_low: str = "green",
    style_mid: str = "cyan",
    style_high: str = "blue",
    empty: str = "n/a",
    glyph: str = "━",
    empty_glyph: str = "─",
) -> Text:
    """0~1 比例 → 细线条 + 按阈值变色（KV Cache 水位、显存占用等）。

    配色只走绿→青→蓝：红/黄是错误与告警色，拿来画占用率会让满负荷的
    正常状态看起来像故障（真机反馈）。线条用 ``━``/``─`` 而不是全块 ``█``，
    一排三条并排时不抢眼。

    ``ratio is None`` 时返回 dim 的 ``n/a`` —— 数据缺失不得渲染成空条，
    空条会被读成"占用为 0"，那是危险的误读（DESIGN §4.1）。
    """
    if ratio is None:
        return Text(empty, style="dim")
    value = max(0.0, min(1.0, float(ratio)))
    filled = int(round(value * width))
    style = style_high if value >= 0.9 else (style_mid if value >= 0.7 else style_low)
    return Text(glyph * filled + empty_glyph * (width - filled), style=style)


def display_cells(value: str) -> int:
    """终端里占几格：CJK 一字两格。``wcwidth`` 是 rich 的依赖，测不了退回字符数。"""
    try:
        from wcwidth import wcswidth

        width = wcswidth(value)
    except Exception:  # noqa: BLE001 - 量不了就退化，对齐丑总比崩了好
        return len(value)
    return width if width >= 0 else len(value)


def pad_cells(value: str, width: int, *, align: str = "<") -> str:
    """按**显示宽度**补齐 —— ``f"{label:<12}"`` 数的是字符，CJK 一字两格。

    中英混排的标签行（并发、延迟、吞吐…）只要标签宽度不一律，进度条/数值
    就各排各的队，真机看板被点名「不对齐」的根因就在这。
    """
    padding = " " * max(0, width - display_cells(value))
    return value + padding if align == "<" else padding + value


def clip_cells(value: str, width: int) -> str:
    """按**显示宽度**截断，放不下就以 ``…`` 收尾（状态栏模型名之类的单行文本）。"""
    if width <= 0:
        return ""
    if display_cells(value) <= width:
        return value
    kept: list[str] = []
    used = 0
    for char in value:
        char_width = display_cells(char)
        if used + char_width > width - 1:
            break
        kept.append(char)
        used += char_width
    return "".join(kept) + "…"


def gauge_row(
    label: str,
    ratio: float | None,
    *,
    label_width: int = 10,
    bar_width: int = 12,
    right: str = "",
    right_width: int = 0,
    style: str | None = None,
) -> Text:
    """``标签 ██████░░░░ 右值`` 的一行仪表。

    标签按**显示宽度**补齐（CJK 两格）、右值给固定列宽并右对齐 —— 两头都在
    列上，条才像同一把尺子上刻出来的。
    """
    text = Text()
    text.append(pad_cells(label, label_width), style=style or "dim")
    text.append(" ")
    text.append_text(bar(ratio, width=bar_width))
    if right:
        text.append(" ")
        text.append(
            pad_cells(right, right_width, align=">") if right_width else right, style="bold"
        )
    return text


def delta_indicator(
    current: float | None,
    previous: float | None,
    *,
    better_when_lower: bool = False,
    digits: int = 1,
    tolerance: float = 0.0,
) -> Text:
    """当前值 vs 历史值的涨跌箭头；颜色按"变好/变坏"而非按正负。

    ``better_when_lower=True`` 用于延迟类指标 —— 延迟上升要显红而不是绿。
    """
    if current is None or previous is None:
        return Text(" → n/a", style="dim")
    diff = current - previous
    if abs(diff) <= tolerance:
        return Text(" →", style="dim")
    improved = (diff < 0) if better_when_lower else (diff > 0)
    arrow = "↑" if diff > 0 else "↓"
    return Text(f" {arrow}{abs(diff):,.{digits}f}", style="green" if improved else "red")


def mini_bars(
    values: Sequence[float | None],
    *,
    width: int = 24,
    high_style: str = "magenta",
    low_style: str = "blue",
    threshold: float | None = None,
) -> Text:
    """逐批事件的迷你柱状（prefill/decode 交替节律）。

    ``threshold`` 之上换色 —— 用于"这批是不是超大的 prefill"一眼可辨。
    """
    data = [float(v) for v in values if v is not None]
    if not data:
        return Text("·" * max(1, min(width, 6)), style="dim")
    data = data[-width:]
    hi = max(data) or 1.0
    out = Text()
    for value in data:
        level = int(round(max(0.0, value) / hi * (len(BAR_CHARS) - 1)))
        char = BAR_CHARS[level] if level > 0 else "▁"
        over = threshold is not None and value >= threshold
        out.append(char, style=high_style if over else low_style)
    return out


def traffic_light(state: str | None) -> Text:
    """三态徽标：ok / warn / bad / unknown。"""
    mapping = {
        "ok": ("●", "green"),
        "warn": ("●", "yellow"),
        "bad": ("●", "red"),
        "unknown": ("○", "dim"),
    }
    char, style = mapping.get(state or "unknown", mapping["unknown"])
    return Text(char, style=style)
