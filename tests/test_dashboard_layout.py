"""看板布局：行高是算出来的，窗口必须齐平在格子里。

真机反馈「各小窗口布局很不协调，都不在一个面」：每个 pane 的 ``ctx.height`` 拿的是
**整屏高度**，logs 按整屏铺、alerts 只有三行，行高全凭内容互相顶歪。修复把行高
显式分配（``_row_heights``）并让每个 Panel 强制等高；这里钉住三件事：
分配本身守恒、同排 Panel 等高、整屏行数不超终端。
"""

from __future__ import annotations

import io
from pathlib import Path

from rich.console import Console

from sgl_cli.config.manager import ConfigManager
from sgl_cli.ui.dashboard.app import DashboardApp, _row_heights


def test_row_heights_fills_and_keeps_minimum() -> None:
    """按需求分配 + 余数给需求最大的行（通常是 logs）；不留悬空行。"""
    heights = _row_heights([4, 7, 6, 8], 26)
    assert all(h >= 3 for h in heights)
    assert sum(heights) == 26
    assert heights == [4, 7, 6, 9]  # 8.32→8，余数 1 补给需求最大的 logs 行


def test_row_heights_tiny_terminal_floors_at_three() -> None:
    """终端再矮也每行 3 行保命 —— 放不下就允许溢出滚动，不能压成 0 行。"""
    assert _row_heights([7, 7, 7, 7], 8) == [3, 3, 3, 3]


def test_row_heights_empty_layout() -> None:
    assert _row_heights([], 10) == []


def test_row_heights_respects_caps_and_stops_at_total() -> None:
    """总览固定卡片不拉长；折线/请求表轮流吃余高，上限用完不再硬塞。"""
    caps: list[int | None] = [5, 12, 8, 31]
    assert _row_heights([5, 6, 8, 5], 26, caps=caps) == [5, 7, 8, 6]
    assert _row_heights([5, 6, 8, 5], 56, caps=caps) == [5, 12, 8, 31]
    assert _row_heights([5, 6, 8, 5], 60, caps=caps) == [5, 12, 8, 31]


def test_row_heights_shortfall_keeps_small_rows_whole() -> None:
    """放不下全部需求时小窗口保底、最大的行被压 —— 顶栏不许只剩 2 行内容。"""
    # overview 四行需求，avail 26 < 30：顶栏/吞吐/会话整行保住，最近请求吃紧缩
    assert _row_heights([5, 7, 8, 10], 26) == [5, 7, 8, 6]
    assert _row_heights([5, 7, 8, 10], 24) == [5, 7, 8, 4]


def test_dashboard_screen_aligns_rows_and_fills_terminal(
    tmp_path: Path, registry, handle, monkeypatch
) -> None:
    """同排窗口等高（「一个面」），所有行加起来正好是可分配区，不超终端。"""
    app = DashboardApp(handle, config=ConfigManager(config_dir=tmp_path / "cfg"), registry=registry)
    layout = app._ensure_layout(100)
    width, height = 100, 30

    # rich 的 Table.Row 不暴露 cells，就不往实现细节里钻：在套边框这一层监听
    # 每个 Panel 的行高，按 layout 的行结构分组 —— 钉的是行为，不是私有属性。
    made: list[tuple[str, int | None]] = []
    original = app._pane_panel

    def spy(spec, *, focused, avail_height=None, avail_width=None):
        panel = original(spec, focused=focused, avail_height=avail_height, avail_width=avail_width)
        made.append((spec.id, panel.height))
        return panel

    monkeypatch.setattr(app, "_pane_panel", spy)
    screen = app._dashboard_screen(layout, width, height)

    row_sizes = [
        len(r) for r in ([c for c in row if c.pane_id in registry] for row in layout.rows()) if r
    ]
    assert sum(row_sizes) == len(made) > 0
    total = 0
    cursor = 0
    for size in row_sizes:
        heights = [h for _, h in made[cursor : cursor + size]]
        cursor += size
        assert all(h is not None for h in heights), "窗口没有强制行高，又会被内容顶歪"
        assert len(set(heights)) == 1, f"同一排高度不齐: {heights}"
        assert heights[0] is not None
        total += heights[0]
    assert total + 4 == height  # 状态行 + 两个空行 + 提示行之外的行数正好分完

    # 整屏真渲染一遍：行数不得超过终端高度（超了就是又在刷滚动条）
    buf = io.StringIO()
    console = Console(width=width, height=height, file=buf, record=True)
    console.print(screen)
    printed = [line for line in buf.getvalue().splitlines() if line.strip()]
    assert len(printed) <= height


# ------------------------------------------------ 标签按显示宽度补齐（真机反馈：条不对齐）


def test_alerts_does_not_own_a_row() -> None:
    """真机反馈「告警位置和其他在一起，不要单独」：默认布局里告警不许独占一行。"""
    from sgl_cli.ui.dashboard.registry import DEFAULT_CELLS

    alert_row = DEFAULT_CELLS["alerts"][1]
    roommates = [p for p, (_c, r, _w) in DEFAULT_CELLS.items() if r == alert_row and p != "alerts"]
    assert roommates, "告警独占一行浪费一整排，用户已点名"


def test_gauge_row_pads_by_display_cells() -> None:
    """CJK 标签一字两格：``:<12`` 数字符，中英混排的进度条各排各的队。"""
    from sgl_cli.ui.sparkline import display_cells, gauge_row

    for label in ("运行", "运行请求数", "排队", "queue"):
        text = gauge_row(label, 0.5, label_width=12)
        assert display_cells(text.plain[: text.plain.index("━")]) == 13  # 12 + 空格


def test_concurrency_bars_start_in_one_column(tmp_path) -> None:
    """并发窗口：四条 CJK 标签宽窄不一，方块条必须同列起笔。"""
    from types import SimpleNamespace

    from sgl_cli.ui.dashboard.pane import RenderContext
    from sgl_cli.ui.dashboard.panes.load import render_concurrency
    from sgl_cli.ui.sparkline import display_cells

    loads = SimpleNamespace(
        num_running_reqs=3,
        num_queue_reqs=1,
        num_waiting_reqs=0,
        num_unreceived_reqs=0,
        max_running_requests=8,
    )
    text = render_concurrency(
        RenderContext(handle=None, frame_data={"loads": loads, "prometheus": None})
    )
    bar_rows = [line for line in text.plain.splitlines() if "━" in line or "─" in line]
    assert len(bar_rows) == 4

    def first_bar(line: str) -> int:
        found = [i for ch in ("━", "─") if (i := line.find(ch)) != -1]
        return min(found)

    offsets = {display_cells(line[: first_bar(line)]) for line in bar_rows}
    assert offsets == {13}, f"进度条起笔不齐: {offsets}"


def test_concurrency_bars_scale_with_width(tmp_path, registry, handle) -> None:
    """宽终端里条不该只刻 12 格（浪费），窄格子又不能溢出。"""
    from types import SimpleNamespace

    from sgl_cli.ui.dashboard.pane import RenderContext
    from sgl_cli.ui.dashboard.panes.load import render_concurrency

    loads = SimpleNamespace(
        num_running_reqs=3,
        num_queue_reqs=1,
        num_waiting_reqs=0,
        num_unreceived_reqs=0,
        max_running_requests=8,
    )
    widths = {}
    for label, w in (("wide", 100), ("narrow", 30)):
        ctx = RenderContext(handle=None, width=w, frame_data={"loads": loads, "prometheus": None})
        text = render_concurrency(ctx)
        line = next(ln for ln in text.plain.splitlines() if "━" in ln or "─" in ln)
        widths[label] = line.count("━") + line.count("─")
    assert widths["wide"] > widths["narrow"]
    assert widths["narrow"] >= 8


def test_redraw_overwrites_without_clearing_screen(tmp_path, registry, handle, monkeypatch) -> None:
    """真机「屏幕不断闪」：每帧 ``console.clear()`` 会让终端白闪一下。

    原地重绘必须只写光标归位 + 内容 + 补擦尾行，绝不能再出现整屏擦除（``\\033[2J``）。
    """
    import io

    from rich.console import Console

    from sgl_cli.ui.dashboard import app as app_module

    buf = io.StringIO()
    recording = Console(file=buf, width=100, height=30, force_terminal=True)
    monkeypatch.setattr(app_module, "console", recording)

    dash = DashboardApp(
        handle, config=ConfigManager(config_dir=tmp_path / "cfg"), registry=registry
    )
    dash._redraw(dash._dashboard_screen(dash._ensure_layout(100), 100, 30), 30)
    first = buf.getvalue()
    dash._last_lines = 999  # 假装上一帧更长，逼出补擦尾行路径
    dash._redraw(dash._dashboard_screen(dash._ensure_layout(100), 100, 30), 30)
    second = buf.getvalue()[len(first) :]

    # 第一帧可以清屏一次；第二帧（用户看到的一秒一帧）绝不能有整屏擦除
    assert "\033[2J" in first
    assert "\033[2J" not in second, "第二帧又擦全屏 = 白闪回来了"
    assert "\033[H" in second  # 光标归位覆写
    assert "\033[J" in second  # 只擦上一帧多出的尾行


def test_gauge_row_right_aligns_value_column() -> None:
    """右值固定列宽右对齐：数字位数不同也要在同一列收尾。"""
    from sgl_cli.ui.sparkline import display_cells, gauge_row

    narrow = gauge_row("运行", 0.5, label_width=12, right="9", right_width=5).plain
    wide = gauge_row("运行", 0.5, label_width=12, right="1234", right_width=5).plain
    assert display_cells(narrow) == display_cells(wide)
    assert wide.rstrip().endswith("1234") and narrow.rstrip().endswith("9")


def test_latency_labels_align_before_avg_column() -> None:
    """延迟窗口同理：三个中文标签（TTFT/端到端/排队时间）后面 avg 必须同列。"""
    from types import SimpleNamespace

    from sgl_cli.ui.dashboard.pane import RenderContext
    from sgl_cli.ui.dashboard.panes.perf import render_latency
    from sgl_cli.ui.sparkline import display_cells

    prom = SimpleNamespace(prompt_latency_avg=0.5, e2e_latency_avg=1.2, queue_latency_avg=0.05)
    rendered = render_latency(RenderContext(handle=None, frame_data={"prometheus": prom}))
    # 契约返回单个 renderable（Group：标题 + 正文），对齐看的是正文那份 Text
    text = rendered.renderables[-1] if hasattr(rendered, "renderables") else rendered
    rows = [line for line in text.plain.splitlines() if "avg" in line]
    assert len(rows) == 3
    offsets = {display_cells(line[: line.index("avg")]) for line in rows}
    assert len(offsets) == 1, f"avg 列不齐: {offsets}"


def test_default_layout_keeps_every_pane_at_120_columns(registry) -> None:
    """默认布局在 120 列终端上不许裁窗口，日志独占整排。

    曾经把告警塞进 kv/gpu/scheduler 那排变成一排四个：``plan_layout`` 按最小宽度
    裁掉权重最轻的 GPU —— 真机上就是「GPU 窗口整块不见了」。现在四排：指标 3+3、
    运维 2、日志独占最后一排（真机抱怨日志太窄看不到内容，列宽比行高更致命）。
    """
    layout = registry.plan_layout(width=120)
    assert layout.hidden == []
    assert len(layout.cells) == len(registry.enabled())
    rows = layout.rows()
    assert len(rows) == 4
    logs_row = [row for row in rows if any(cell.pane_id == "logs" for cell in row)]
    assert len(logs_row) == 1
    assert [cell.pane_id for cell in logs_row[0]] == ["logs"], "日志独占整排才不被截断"


def test_status_line_has_no_placeholders_or_raw_keys(tmp_path: Path, registry, handle) -> None:
    """状态栏不许漏出 ``{seconds}`` 占位符或 ``pane.session.title`` 裸 key。

    两者都真实发生过：语言包键改了名字、拼 key 的方式对不上，用户看到的就是
    一行占位符；焦点标题又会把状态栏顶到折行，焦点指示掉到下一行。
    """
    from sgl_cli.ui.sparkline import display_cells

    app = DashboardApp(handle, config=ConfigManager(config_dir=tmp_path / "cfg"), registry=registry)
    app.focus.set_order(app.registry.plan_layout(width=120).order())
    app._freshness_text = lambda: "0.3s ago"  # type: ignore[method-assign]

    for width in (120, 90, 80):
        line = app._status_line(width)
        assert "{" not in line.plain and "}" not in line.plain, line.plain
        assert "pane." not in line.plain, line.plain
        assert display_cells(line.plain) <= width - 1


def test_latency_percentile_lines_fit_pane_width() -> None:
    """分位数单独一行，且任何一行都不许超过格子宽度（折行会把指标拆散）。"""
    from sgl_cli.metrics.snapshot import PrometheusSample
    from sgl_cli.metrics.sources import E2E_LATENCY, PROMPT_LATENCY, QUEUE_LATENCY
    from sgl_cli.ui.dashboard.pane import RenderContext
    from sgl_cli.ui.dashboard.panes.perf import render_latency
    from sgl_cli.ui.sparkline import display_cells

    prom = PrometheusSample(
        prompt_latency_avg=0.185,
        e2e_latency_avg=4.312,
        queue_latency_avg=0.008,
        histogram_counts={
            PROMPT_LATENCY: {0.05: 120, 0.1: 480, 0.2: 900, 0.5: 1100, 1.0: 1180},
            E2E_LATENCY: {1.0: 90, 2.0: 420, 4.0: 880, 8.0: 1120, 16.0: 1180},
            QUEUE_LATENCY: {0.001: 300, 0.005: 900, 0.01: 1120, 0.05: 1180},
        },
    )
    for width in (36, 52):
        rendered = render_latency(
            RenderContext(handle=None, width=width, frame_data={"prometheus": prom})
        )
        text = rendered.renderables[-1] if hasattr(rendered, "renderables") else rendered
        lines = text.plain.splitlines()
        assert any("p50=" in line for line in lines)
        assert all(display_cells(line) <= width for line in lines), text.plain
