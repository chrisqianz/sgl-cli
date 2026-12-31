"""braille 折线：点阵多行输出、峰值落顶、空数据占位。"""

from sgl_cli.ui.sparkline import braille_chart


def test_braille_chart_shape_and_peak() -> None:
    text = braille_chart([0, 0, 0, 10, 0, 0], width=6, height=3)
    lines = text.plain.split("\n")
    assert len(lines) == 3
    # 峰值在顶行；底行有全 0 的点列
    assert any(ord(ch) > 0x2800 for ch in lines[0])
    assert any(ord(ch) > 0x2800 for ch in lines[-1])
    # 6 个点列 → 3 个字符宽
    assert max(len(line) for line in lines) <= 3


def test_braille_chart_empty_placeholder() -> None:
    assert braille_chart([]).plain == "········"


def test_braille_chart_stretches_short_series_to_full_width() -> None:
    """短序列插值拉满整宽：尖峰成斜坡，右半边不再空着。"""
    text = braille_chart([0, 0, 0, 10, 0, 0], width=20, height=3)
    lines = text.plain.split("\n")
    assert max(len(line) for line in lines) == 10  # 20 点列 → 10 字符
    # 峰值在顶行，且斜坡点落在峰值两侧的列上（不是单列孤峰）
    assert sum(1 for ch in lines[0] if ord(ch) > 0x2800) >= 2


def test_bar_uses_thin_green_blue_palette() -> None:
    """条不许用红/黄告警色，细线而非全块。"""
    from sgl_cli.ui.sparkline import bar

    low, mid, high = bar(0.3), bar(0.8), bar(0.95, width=20)
    assert low.style == "green" and mid.style == "cyan" and high.style == "blue"
    assert "█" not in high.plain and "━" in high.plain and "─" in high.plain
