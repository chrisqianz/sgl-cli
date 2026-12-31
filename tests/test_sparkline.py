"""braille 折线：点阵多行输出、峰值落顶、空数据占位。"""

from sgl_cli.ui.sparkline import braille_chart


def test_braille_chart_shape_and_peak() -> None:
    text = braille_chart([0, 0, 0, 10, 0, 0], height=3)
    lines = text.plain.split("\n")
    assert len(lines) == 3
    # 峰值在顶行；底行有全 0 的点列
    assert any(ord(ch) > 0x2800 for ch in lines[0])
    assert any(ord(ch) > 0x2800 for ch in lines[-1])
    # 6 个点列 → 3 个字符宽
    assert max(len(line) for line in lines) <= 3


def test_braille_chart_empty_placeholder() -> None:
    assert braille_chart([]).plain == "········"
