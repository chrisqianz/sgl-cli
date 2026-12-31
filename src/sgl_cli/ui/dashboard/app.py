"""看板主循环：等帧 → 算布局 → 渲染 → 读键。

三条硬规则（详见 DESIGN.md §4 与 ADR-2）：

1. **渲染线程不做任何网络/磁盘 IO** —— 数据只从 :class:`TelemetryCollector` 的快照里取。
   服务端卡死时界面依然能按键退出。
2. **单个 pane 崩不掉整个看板** —— 每个 pane 的 render 都过 :meth:`_safe_render`，
   异常就地变成红色错误块并记住 traceback，``v`` 键可看。
3. **布局按权重算，不由 pane 自己决定** —— 窄终端下先砍最窄的 pane，而不是让 rich 把
   内容挤成一团乱码。
"""

from __future__ import annotations

import logging
import os
import time
import traceback
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from rich.align import Align
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ...config.manager import get_config
from ...i18n import t
from ..common import console, prompt_text
from ..components import key_hint, status_pill
from ..keys import KeyReader
from ..navigation import prompt_choice
from ..sparkline import clip_cells, display_cells
from .collector import TelemetryCollector
from .focus import FocusRing
from .pane import RenderContext
from .registry import Layout, LayoutCell, get_registry

if TYPE_CHECKING:  # pragma: no cover
    from ...server.manager import ServerHandle
    from .registry import PaneRegistry

logger = logging.getLogger(__name__)

#: 空闲时轮询按键的粒度（秒）。太小空转，太大按键发黏 —— 80ms 手感与 CPU 都合适。
KEY_POLL_INTERVAL = 0.08
#: 状态栏里"数据 X 秒前"的最小重绘间隔（秒）
MIN_RENDER_INTERVAL = 0.25

#: ``sgl dashboard --layout <name>`` 的预设：名字 → 要开的 pane id。
#: 预设只筛“看哪些”，不改摆放 —— 摆放永远由注册表按终端宽度算（ADR-3）。
#: 每个预设都带 ``alerts``：不管用户想看性能还是运维，异常都应该顺手瞥到。
LAYOUT_PRESETS: dict[str, tuple[str, ...]] = {
    "grid": (
        "alerts",
        "session",
        "concurrency",
        "throughput",
        "kv_cache",
        "gpu",
        "scheduler",
        "logs",
        "latency",
    ),
    "ops": ("alerts", "session", "concurrency", "scheduler", "logs"),
    "perf": ("alerts", "throughput", "kv_cache", "gpu", "latency"),
    "focus": (
        "alerts",
        "session",
        "concurrency",
        "throughput",
        "kv_cache",
        "gpu",
        "scheduler",
        "logs",
        "latency",
    ),
    # 总览：顶栏 + 吞吐双卡 + 资源/会话延迟 + 最近请求（只放有真实数据源的 pane）。
    "overview": (
        "overview_header",
        "decode",
        "prefill",
        "resources",
        "session_latency",
        "recent_requests",
    ),
}


def _column_widths(row: Sequence[LayoutCell], width: int, *, min_width: int = 12) -> list[int]:
    """按权重把整屏宽度分给一排窗口，返回每个**格子内容**的宽度。

    相邻格子之间有 2 格空隙（``Table.grid(padding=(0, 1))``）；余数给最后一列，
    保证一行正好铺满——不要留半列空当，也别超出屏幕。
    """
    weights = [max(1, int(cell.weight)) for cell in row]
    total_weight = max(1, sum(weights))
    # 每列还要吃掉 4 格（左右边框 2 + 左右内边距 2），列间空隙 2 格
    gaps = 2 * (len(row) - 1)
    usable = max(min_width * len(row), width - gaps - 4 * len(row))
    widths: list[int] = []
    consumed = 0
    for index, weight in enumerate(weights):
        if index == len(weights) - 1:
            widths.append(max(min_width, usable - consumed))
        else:
            share = max(min_width, int(usable * weight / total_weight))
            widths.append(share)
            consumed += share
    return widths


def _row_heights(mins: list[int], avail: int, *, caps: list[int | None] | None = None) -> list[int]:
    """把 ``avail`` 行按各行需求分掉 —— 行高是算出来的，不是被内容顶出来的。

    真机抱怨「各小窗口都不在一个面」：logs 按整屏高、alerts 三行，行高全凭内容。
    需求取每行内窗口的 ``min_height`` 最大值；最少 3 行保命；四舍五入的余数给
    需求最大的那行（通常是 logs）。终端矮到连每行 3 行都放不下时允许溢出滚动。

    放不下全部需求时（avail < sum）改按需求从小到大保底：先每行 3 行，
    再把余量按需求升序补到需求值 —— 小窗口（总览顶栏、吞吐卡）整行保住，
    只有需求最大的行（最近请求表）被压。按比例分时顶栏只剩 2 行内容、
    KV 条被裁，最近请求却占满，1190×600 就「看不到总览」。

    ``caps`` 给出各行可扩展上限（总览固定卡片不拉高，折线/请求表吸收余高）：
    多余高度按可扩展行轮流 +1 分配，不再把顶栏/资源/会话一起按比例拉成长条。
    上限用完仍有余量的极端大窗，余数留给屏幕底部空白，提示行仍贴底。
    """
    if not mins:
        return []
    need = [max(3, int(m)) for m in mins]
    total = sum(need)
    if avail < 3 * len(need):
        return [3] * len(need)  # 再矮也每行 3 行保命，放不下就溢出滚动
    if avail < total:
        heights = [3] * len(need)
        extra = avail - 3 * len(need)
        for index in sorted(range(len(need)), key=lambda i: need[i]):
            give = min(need[index] - 3, extra)
            heights[index] += give
            extra -= give
            if extra <= 0:
                break
        return heights
    if caps is not None and any(c is not None for c in caps):
        heights = need[:]
        extra = avail - total
        flexible: list[tuple[int, int]] = []
        for i, cap in enumerate(caps):
            if cap is not None and heights[i] < cap:
                flexible.append((i, cap))
        while extra > 0 and flexible:
            progressed = False
            for i, cap in flexible:
                if extra <= 0:
                    break
                if heights[i] < cap:
                    heights[i] += 1
                    extra -= 1
                    progressed = True
            flexible = [(i, cap) for i, cap in flexible if heights[i] < cap]
            if not progressed:
                break
        # 上限用完仍有余量的极端大窗不再硬塞给固定卡片；留给屏幕底部空白（提示行仍贴底）
        return heights
    heights = [max(3, int(avail * n / total)) for n in need]
    leftover = avail - sum(heights)
    if leftover > 0:
        heights[max(range(len(need)), key=lambda i: need[i])] += leftover
    return heights


class DashboardApp:
    """交互式看板。"""

    def __init__(
        self,
        handle: ServerHandle | None,
        *,
        config: Any = None,
        registry: PaneRegistry | None = None,
        refresh_ms: int | None = None,
        history_length: int | None = None,
    ) -> None:
        self.handle = handle
        self.config = config or get_config()
        self.prefs: dict[str, Any] = self.config.get_ui_preferences()
        # 看板旋钮住在 ``config.yaml`` 的 ``ui.dashboard`` 下，不是 ``ui`` 顶层
        self.dashboard_prefs: dict[str, Any] = dict(self.prefs.get("dashboard") or {})

        self.refresh_ms = int(refresh_ms or self.dashboard_prefs.get("refresh_ms", 1000))
        self.registry = registry or get_registry()
        self.registry.apply_prefs(self.dashboard_prefs)

        self.collector = TelemetryCollector(
            handle,
            interval=max(0.2, self.refresh_ms / 1000.0),
            history_length=int(history_length or self.dashboard_prefs.get("history_length", 600)),
        )
        self.focus = FocusRing()

        self._layout: Layout | None = None
        self._layout_size: tuple[int, int] | None = None
        self._layout_cycle = 0
        self._frame = 0
        self._crashes: dict[str, str] = {}
        self._log_scroll = 0
        self._log_filter = ""
        self._show_help = False
        self._show_crash: str | None = None
        self._flash: tuple[str, float] | None = None
        self._quit = False
        self._next_render = 0.0
        self._keys: KeyReader | None = None
        # 上一帧真正打出去的行数 —— 原地重绘时靠它决定补擦几行（见 :meth:`_redraw`）
        self._last_lines = 0
        self._painted_once = False

    # ================= 入口 =================

    def run(self) -> int:
        """进入交互循环。返回退出码（0 正常，130 被 Ctrl-C 打断）。"""
        self.collector.start()
        try:
            with KeyReader() as keys:
                if not keys.interactive:
                    # 管道 / CI：只渲染一帧，绝不阻塞等键
                    self.render_once()
                    return 0
                # 交互会话：藏起光标（覆写式重绘里光标到处跳本身就是一种闪）
                self._cursor(False)
                try:
                    return self._loop(keys)
                finally:
                    self._cursor(True)
        except KeyboardInterrupt:  # pragma: no cover - 取决于终端
            return 130
        finally:
            self.collector.stop()
            self.persist_prefs()

    @staticmethod
    def _cursor(visible: bool) -> None:
        if console.is_terminal:
            console.file.write("\033[?25h" if visible else "\033[?25l")
            console.file.flush()

    def persist_prefs(self) -> None:
        """把窗口开关 / 格子位置写回 ``config.yaml`` 的 ``ui.dashboard.panes``。

        退出时做，而不是每次按键都做：配置目录可能在网络盘上，写失败也不应该
        影响已经看完的看板。
        """
        try:
            self.config.set("ui.dashboard.panes", self.registry.to_prefs().get("panes", {}))
        except (OSError, ValueError) as exc:
            logger.debug("保存看板偏好失败（忽略）：%s", exc)

    def _loop(self, keys: KeyReader) -> int:
        self._keys = keys
        while not self._quit:
            new_frame = self.collector.wait_for_frame(self._frame, timeout=KEY_POLL_INTERVAL)
            frame_changed = new_frame != self._frame
            self._frame = new_frame

            # 一次把缓冲区里的键吃干，避免连按 Tab 时手感迟钝
            for _ in range(16):
                key = keys.read(timeout=0.0)
                if key is None:
                    break
                if not self._dispatch(key):
                    return 0

            now = time.monotonic()
            if frame_changed or self._show_help or now >= self._next_render:
                self._render()
                self._next_render = now + MIN_RENDER_INTERVAL
        return 0

    def render_once(self) -> None:
        """非交互渲染一帧（``--once`` 或非 TTY）。"""
        # 没起采集线程时至少采一次，否则屏幕全空
        if self.handle is not None and self._frame == 0:
            try:
                self.collector._poll_once()  # noqa: SLF001 - 单次同步采集是有意的
                self._frame = self.collector.frame
            except Exception:  # noqa: BLE001
                logger.debug("one-shot poll failed", exc_info=True)
        self._render()

    # ================= 渲染 =================

    def _render(self) -> None:
        width, height = console.size
        width = max(40, int(width or 80))
        height = max(12, int(height or 24))

        layout = self._ensure_layout(width)
        self.focus.set_order(layout.order())

        try:
            if self._show_help:
                screen = self._help_screen(width, height)
            elif self._show_crash:
                screen = self._crash_screen(self._show_crash, width, height)
            else:
                screen = self._dashboard_screen(layout, width, height)
            self._redraw(screen, height)
        except Exception as exc:  # noqa: BLE001 - 看板本身崩了也要留下能看的字
            console.clear()
            console.print(f"[red]dashboard render failed: {type(exc).__name__}: {exc}[/red]")
            for line in traceback.format_exc().splitlines()[-12:]:
                console.print(f"[dim]{line}[/dim]")

    def _redraw(self, screen: Any, height: int) -> None:
        """原地重绘：光标回左上、覆写，只擦掉上一帧多余的尾行 —— 不擦全屏。

        真机「屏幕不断闪」的根因就是每帧一次 ``console.clear()``：整屏擦除会让
        终端闪一下白的，一秒一帧就是每秒白闪一次。``Live`` 的做法是光标归位后
        直接覆写、末尾按上一帧多出的行数补擦 ``\\033[K``。上一帧的行数自己记，
        比每帧问终端靠谱（宽度换行会让 ``screen`` 的行数和渲染行数对不上）。
        """
        if not console.is_terminal:
            # --once / 重定向到文件：直出，不往流里塞光标控制码
            console.print(screen)
            return
        with console.capture() as capture:
            console.print(screen)
        rendered = capture.get()
        lines = rendered.count("\n")
        file = console.file
        if not self._painted_once:
            console.clear()  # 只有第一帧配得上一次真正的清屏
            self._painted_once = True
        else:
            file.write("\033[H")  # 光标回左上角，不擦屏
        file.write(rendered)
        if self._last_lines > lines:  # 上一帧更长 → 抹掉残留的尾行
            file.write(f"\033[{lines + 1};1H\033[J")
        file.flush()
        self._last_lines = lines

    def _dashboard_screen(self, layout: Layout, width: int, height: int) -> Any:
        rows = [[c for c in row if c.pane_id in self.registry] for row in layout.rows()]
        rows = [row for row in rows if row]
        if not rows:
            return Group(self._status_line(width), "", self._hints_line())
        # 每行的高度是算出来的，不是被内容顶出来的：真机上 logs 按整屏高、alerts
        # 只有三行，行高全凭内容 —— 用户看到的「都不在一个面」就是这么来的。
        # 先把 chrome 之外的行数按各行需求分掉，再让每个 Panel 强制等高（多余裁掉）。
        chrome = 4  # 状态行 + 空行 + 空行 + 提示行
        mins = [
            max(int(self.registry.must_get(c.pane_id).min_height or 3) for c in row)
            for row in rows
        ]
        caps: list[int | None] = []
        for row in rows:
            specs = [self.registry.must_get(c.pane_id) for c in row]
            known = [int(spec.max_height) for spec in specs if spec.max_height is not None]
            if len(known) != len(specs):
                caps.append(None)  # 行内有无上限 pane，整行仍可伸展
            else:
                caps.append(max(known))
        avail_rows = max(3 * len(rows), height - chrome)
        heights = _row_heights(mins, avail_rows, caps=caps)
        body: list[Any] = []
        for row, row_h in zip(rows, heights, strict=False):  # 布局少一项时少画一行，不抛
            table = Table.grid(padding=(0, 1), collapse_padding=False)
            # 列宽自己算、显式钉死：交给 Table 按 ratio 分配时，它会先满足
            # “内容想要多宽”——空态下告警的长句会把整排顶出屏幕（延迟面板
            # 右半边直接被切掉）。钉死之后，内容只能在格子里折行。
            widths = _column_widths(row, width)
            for col_w in widths:
                table.add_column(width=col_w + 4)  # +4 = 边框 2 + 内边距 2
            rendered = []
            for cell, col_w in zip(row, widths, strict=False):  # 同上
                spec = self.registry.must_get(cell.pane_id)
                focused = self.focus.is_focused(spec.id)
                # pane 拿到的宽高就是它真正能用的格子：日志按行预算出、
                # 告警按行预算截，横向也不会在半词处被边框劈开
                rendered.append(
                    self._pane_panel(spec, focused=focused, avail_height=row_h, avail_width=col_w)
                )
            table.add_row(*rendered)
            body.append(table)

        parts: list[Any] = [self._status_line(width), ""]
        parts.extend(body)
        parts.extend([""] * max(0, avail_rows - sum(heights)))  # 上限余量 → 底部空白，提示贴底
        parts.append("")
        parts.append(self._hints_line())
        return Group(*parts)

    def _pane_panel(
        self,
        spec: Any,
        *,
        focused: bool,
        avail_height: int | None = None,
        avail_width: int | None = None,
    ) -> Panel:
        """给 pane 套边框。

        这里**不写 Panel 标题**：每个 pane 自己用 :func:`title_text` 画左对齐的标题行
        （带计数），再给 Panel 加个居中标题就变成“Sessions / Sessions”两份名字，
        小窗口里白占一行。焦点靠边框颜色 + 右上角 ▸ 提示。
        """
        body = self._safe_render(spec, avail_height=avail_height, avail_width=avail_width)
        actions = spec.actions()
        marks = [a.key for a in actions]
        if focused:
            marks.insert(0, "▸")
        subtitle = (
            Text(" ".join(marks), style="bright_cyan" if focused else "dim") if marks else None
        )
        return Panel(
            body,
            title=None,
            subtitle=subtitle,
            border_style="bright_cyan" if focused else "grey37",
            expand=True,
            padding=(0, 1),
            height=avail_height,
        )

    def _safe_render(
        self, spec: Any, *, avail_height: int | None = None, avail_width: int | None = None
    ) -> Any:
        """渲染单个 pane；异常就地兜住，绝不让整个看板消失。"""
        ctx = self._context(pane_height=avail_height, pane_width=avail_width)
        try:
            return spec.render(ctx)
        except Exception as exc:  # noqa: BLE001
            # 堆栈留给 v 视图，格子里只放「哪个窗口崩了 + 怎么查」。
            # 曾经这里把 detail 传给 pane.crashed，模板要的是 {pane}，
            # 于是 format 失败、原样吐花括号 —— 占位符名对齐由
            # tests/test_i18n_placeholders.py 把住。
            self._crashes[spec.id] = f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"
            return Text.assemble(
                (t("pane.crashed", pane=self._pane_title(spec.id)), "red"),
                "\n",
                (t("pane.crashed_hint"), "dim"),
            )

    def _context(
        self, *, pane_height: int | None = None, pane_width: int | None = None
    ) -> RenderContext:
        width, height = console.size
        focused = self.focus.current or ""
        return RenderContext(
            frame=self._frame,
            now=time.time(),
            # pane 看到的是自己格子的宽高，不是整屏 —— 窗口靠 ctx.height 决定
            # 显示多少行，给整屏就会溢出格子，把同排其他窗口顶歪。
            width=int(pane_width or width or 80),
            height=int(pane_height or height or 24),
            focused=bool(focused),
            handle=self.handle,
            frame_data=self.collector.snapshot(),
            history=self.collector.history,
            config=self.config,
            prefs={
                **self.prefs,
                "_scroll": self._log_scroll,
                "_filter": self._log_filter,
                "_focused": focused,
            },
            paused=self.collector.paused,
        )

    # ---- 状态栏 / 提示行 ----

    def _status_line(self, width: int) -> Text:
        """状态栏：模型 · 状态 · 关键指标 · 采集新鲜度 · 当前焦点。

        "数据几秒前"是刻意放的：看板最容易骗人的方式就是静静显示一份过期快照。
        """
        status = "stopped"
        model = self.handle.model_path if self.handle else ""
        if self.handle is not None:
            status = self.handle.status()
            model = self.handle.model_path or model
        if model:
            # 全路径太长会把状态栏顶到折行（▸ 焦点会掉到下一行），只留模型名
            model = os.path.basename(model.rstrip("/"))
        if self.collector.server_gone and status == "healthy":
            status = "stopped"

        rest = Text()
        rest.append("  ")
        rest.append_text(status_pill(status))
        loads = self.collector.snapshot().get("loads")
        running = getattr(loads, "num_running_reqs", None) if loads else None
        queue = getattr(loads, "num_queue_reqs", None) if loads else None
        token_usage = getattr(loads, "token_usage", None) if loads else None
        gen_tps = self.collector.history.latest("gen_tps")
        rest.append("  ")
        rest.append(
            f"{t('field.running')} {running if running is not None else '-'}", style="green"
        )
        rest.append(f" · {t('field.queue')} {queue if queue is not None else '-'}", style="yellow")
        rest.append(
            f" · {t('field.gen_tps')} {gen_tps:.0f}"
            if gen_tps is not None
            else f" · {t('field.gen_tps')} -",
            style="magenta",
        )
        if token_usage is not None:
            pct = token_usage * 100 if token_usage <= 1.5 else token_usage
            rest.append(f" · KV {pct:.0f}%", style="cyan")
        rest.append("  ")
        rest.append(self._freshness_text(), style="dim")
        focused = self.focus.current
        if focused:
            rest.append(f" ▸ {self._pane_title(focused)}", style="bright_cyan")
        if self.collector.paused:
            rest.append(f" ⏸ {t('dashboard.paused')}", style="yellow")
        if self._flash:
            message, until = self._flash
            if until >= time.monotonic():
                rest.append(f"  {message}", style="bold white")
        # 模型名最后拼：剩余宽度全给它，超了按显示宽度截断。状态栏折行会把
        # ▸ 焦点甩到下一行，看起来像多了一行裸文本。
        budget = max(6, width - 1 - display_cells(rest.plain) - 1)
        line = Text()
        line.append(" ")
        line.append(clip_cells(model or t("common.na"), budget), style="bold")
        line.append_text(rest)
        line.truncate(max(8, width - 1), overflow="ellipsis")  # 极窄终端尾部省略，绝不折行
        return line

    def _pane_title(self, pane_id: str) -> str:
        """pane 的显示名走注册表（``t("pane.<id>")``），别再拼 ``pane.<id>.title``。

        那个 key 不存在，状态栏会原样打出 "pane.session.title" —— 真机上就是
        状态栏下面多出一行裸 key。
        """
        spec = self.registry.get(pane_id)
        return spec.title() if spec is not None else pane_id

    def _freshness_text(self) -> str:
        stats = self.collector.stats
        age = time.time() - stats["last_poll"] if stats["last_poll"] else -1.0
        if stats["errors"] and age > self.refresh_ms / 1000 * 6:
            return t("dashboard.frozen", age=f"{age:.0f}")
        if age < 0:
            return t("dashboard.frame", frame=stats["frame"])
        return t("dashboard.updated", age=f"{age:.1f}", frame=stats["frame"])

    def _hints_line(self) -> Text:
        """底部一行按键提示 —— 不给快捷键表，没人会去翻帮助页。"""
        hints = ["tab", "1-9", "j/k", "f", "p", "L", "o", "m", "r", ":", "?", "q"]
        return key_hint([(k, t(f"pane.key.{k}")) for k in hints])

    # ---- 覆盖层 ----

    def _help_screen(self, width: int, height: int) -> Any:
        table = Table(box=None, pad_edge=False, show_header=False)
        table.add_column(justify="right", style="bold bright_cyan")
        table.add_column(style="white")
        for key, _label in _HELP_ROWS:
            table.add_row(key, t(f"dashboard.help.{key}"))
        panes = Table(box=None, pad_edge=False, show_header=False, title=None)
        panes.add_column(justify="right", style="bold")
        panes.add_column(style="white")
        for index, spec in enumerate(self.registry.enabled(), start=1):
            state = "●" if self.focus.is_focused(spec.id) else " "
            panes.add_row(f"{index} {spec.title()}", f"{state} {spec.hint()}")
        body = Group(
            Text(t("dashboard.help.title"), style="bold"),
            "",
            table,
            "",
            Text(t("dashboard.help.panes"), style="bold"),
            panes,
            "",
            Text(t("dashboard.help.dismiss"), style="dim"),
        )
        return Panel(
            Align.center(body),
            title=t("dashboard.help.title"),
            border_style="bright_cyan",
            expand=True,
        )

    def _crash_screen(self, pane_id: str, width: int, height: int) -> Any:
        trace = self._crashes.get(pane_id, t("pane.crashed_none"))
        head = trace.splitlines()[0] if trace else ""
        return Panel(
            Text(trace),
            title=t("pane.crash_detail", pane=self._pane_title(pane_id), error=head),
            # 这屏是崩溃视图，不是日志窗口 —— 以前借用了 log.footer，
            # 三个占位符一个都没传，副标题直接显示 {shown}/{total} 行。
            subtitle=Text(t("pane.crash_back"), style="dim"),
            border_style="red",
            expand=True,
        )

    # ================= 按键 =================

    def _dispatch(self, key: str) -> bool:
        """处理一个按键。返回 ``False`` 表示要退出。"""
        if key in ("ctrl_c", "q", "escape"):
            self._quit = True
            return False
        if key == "tab":
            self.focus.next()
        elif key == "shift_tab":
            self.focus.prev()
        elif key == "right":
            self.focus.next()
        elif key == "left":
            self.focus.prev()
        elif key.isdigit() and len(key) == 1:
            self.focus.jump(int(key) - 1)
        elif key == "?":
            self._show_help = not self._show_help
            self._show_crash = None
        elif key == "v":
            self._show_crash = self.focus.current
            self._show_help = False
        elif key == "p":
            self._toggle_pause()
        elif key == "r":
            self.collector.refresh_now()
            self._flash_message(t("dashboard.refreshing"))
        elif key == "f":
            self._toggle_freeze()
        elif key == "c":
            self._clear_log()
        elif key == "j":
            self._log_scroll = max(0, self._log_scroll - 20)
        elif key == "k":
            self._log_scroll += 20
        elif key == "g":
            self._log_scroll = 0
        elif key == "G":
            self._log_scroll = 10**6
        elif key == "/":
            self._prompt_filter()
        elif key == "L":
            self._cycle_layout()
        elif key == "o":
            self._toggle_focused_visibility()
        elif key == "m":
            self._open_menu()
        elif key == ":":
            self._open_palette()
        elif key in ("up", "down", "home", "end", "pgup", "pgdn"):
            pass  # 预留给 pane 内滚动；未知键不做任何事比误触安全
        return True

    # ---- 按键动作 ----

    def _toggle_pause(self) -> None:
        if self.collector.paused:
            self.collector.resume()
            self._flash_message(t("dashboard.resumed"))
        else:
            self.collector.pause()
            self._flash_message(t("dashboard.paused"))

    def _toggle_freeze(self) -> None:
        logs = getattr(self.handle, "logs", None) if self.handle else None
        if logs is None:
            self._flash_message(t("common.na"))
            return
        if logs.paused:
            logs.resume()
            self._flash_message(t("log.resume"))
        else:
            logs.freeze()
            self._flash_message(t("log.frozen"))

    def _clear_log(self) -> None:
        logs = getattr(self.handle, "logs", None) if self.handle else None
        if logs is not None:
            logs.clear()
            self._log_scroll = 0
            self._flash_message(t("log.cleared"))

    def _prompt_filter(self) -> None:
        """``/`` 给日志加子串过滤。"""
        with self._suspend_keys():
            value = prompt_text(t("log.filter_prompt"), default=self._log_filter, allow_empty=True)
        if value is None:
            return
        self._log_filter = value.strip()
        self._log_scroll = 0

    # ---- 布局预设（CLI ``--layout`` / ``--pane``）----

    def apply_layout_preset(self, name: str) -> bool:
        """按预设只保留相关窗口；``focus`` 预设另切到单列档。

        预设存在界面层而不是配置层：它是一次性的“这次我想看什么”，
        写进 ``ui.yaml`` 会让下次启动莫名其妙少了窗口。
        """
        preset = LAYOUT_PRESETS.get(name)
        if preset is None:
            return False
        wanted = set(preset)
        self.registry.apply_prefs(
            {"panes": {spec.id: {"enabled": spec.id in wanted} for spec in self.registry.all()}}
        )
        self._layout_cycle = 1 if name == "focus" else 0
        self._layout = None
        self._layout_size = None
        self._flash_message(t("dashboard.layout_changed", layout=name))
        return True

    def show_only(self, pane_ids: Sequence[str]) -> list[str]:
        """只开指定窗口，返回其中真正存在的 id（拼错的交给调用方报）。"""
        known = [pid for pid in pane_ids if self.registry.get(pid) is not None]
        if not known:
            return []
        wanted = set(known)
        self.registry.apply_prefs(
            {"panes": {spec.id: {"enabled": spec.id in wanted} for spec in self.registry.all()}}
        )
        self._layout = None
        self._layout_size = None
        return known

    #: ``L`` 键三档排布的文案键：自动 / 单列 / 两列（见 :meth:`_apply_cycle`）。
    _CYCLE_KEYS = (
        "dashboard.variant_auto",
        "dashboard.variant_single",
        "dashboard.variant_two_col",
    )

    def _cycle_layout(self) -> None:
        self._layout_cycle = (self._layout_cycle + 1) % 3
        self._layout = None
        self._layout_size = None
        self._flash_message(
            t("dashboard.layout_changed", layout=t(self._CYCLE_KEYS[self._layout_cycle]))
        )

    def _toggle_focused_visibility(self) -> None:
        focused = self.focus.current
        if not focused:
            return
        enabled = self.registry.toggle(focused)
        self._layout = None
        self._layout_size = None
        key = "dashboard.pane_shown" if enabled else "dashboard.pane_hidden"
        self._flash_message(t(key, pane=self._pane_title(focused)))

    def _open_menu(self) -> None:
        """``m`` 打开 pane 显隐菜单。"""
        options = [
            ("__layout__", t("menu.layout")),
            ("__all__", t("menu.panes_all")),
        ]
        for spec in self.registry.all():
            mark = "●" if self.registry.is_enabled(spec.id) else "○"
            options.append((spec.id, f"{mark} {spec.title()}"))
        with self._suspend_keys():
            choice = prompt_choice("panes", t("menu.panes"), options, allow_back=False)
        if choice is None:
            return
        if choice == "__layout__":
            self._cycle_layout()
            return
        if choice == "__all__":
            self.registry.enable_all()
            self._layout = None
            self._layout_size = None
            return
        self.registry.toggle(choice)
        self._layout = None
        self._layout_size = None

    #: 命令面板条目：(命令, 标题 key)
    PALETTE_COMMANDS: tuple[tuple[str, str], ...] = (
        ("refresh", "menu.refresh"),
        ("pause", "menu.pause"),
        ("resume", "menu.resume"),
        ("layout", "menu.layout"),
        ("panes", "menu.panes"),
        ("clear-log", "menu.clear_log"),
        ("freeze", "menu.freeze_log"),
        ("help", "menu.help"),
        ("refresh-ms", "menu.refresh_ms"),
        ("quit", "menu.quit"),
    )

    def _open_palette(self) -> None:
        with self._suspend_keys():
            choice = prompt_choice(
                "palette",
                t("menu.command_palette"),
                [(cmd, t(key)) for cmd, key in self.PALETTE_COMMANDS],
                allow_back=False,
            )
        if choice:
            self._run_command(choice)

    def _run_command(self, command: str) -> None:
        if command == "refresh":
            self.collector.refresh_now()
        elif command == "pause":
            self.collector.pause()
        elif command == "resume":
            self.collector.resume()
        elif command == "layout":
            self._cycle_layout()
        elif command == "panes":
            self._open_menu()
        elif command == "clear-log":
            self._clear_log()
        elif command == "freeze":
            self._toggle_freeze()
        elif command == "help":
            self._show_help = True
        elif command == "refresh-ms":
            self._prompt_refresh_ms()
        elif command == "quit":
            self._quit = True

    def _prompt_refresh_ms(self) -> None:
        with self._suspend_keys():
            raw = prompt_text(
                t("settings.refresh_ms_prompt"), default=str(self.refresh_ms), allow_empty=True
            )
        if not raw:
            return
        try:
            value = max(200, min(60000, int(raw)))
        except ValueError:
            self._flash_message(t("common.invalid_number", value=raw))
            return
        self.refresh_ms = value
        self.collector._base_interval = value / 1000.0  # noqa: SLF001
        self.collector._interval = value / 1000.0  # noqa: SLF001
        self._flash_message(t("settings.refresh_ms_set", ms=value))

    # ---- 布局 ----

    def _ensure_layout(self, width: int) -> Layout:
        size = (width, self._layout_cycle)
        if self._layout is not None and self._layout_size == size:
            return self._layout
        layout = self.registry.plan_layout(width=width)
        layout = self._apply_cycle(layout)
        self._layout = layout
        self._layout_size = size
        return layout

    def _apply_cycle(self, layout: Layout) -> Layout:
        """``L`` 键的三档：自动 / 单列（按权重）/ 两列。"""
        if self._layout_cycle == 0:
            return layout
        if self._layout_cycle == 1:
            layout.cells = [
                LayoutCell(c.pane_id, 0, index, 1) for index, c in enumerate(layout.cells)
            ]
            layout.columns = 1
            return layout
        cells: list[LayoutCell] = []
        for index, cell in enumerate(layout.cells):
            cells.append(LayoutCell(cell.pane_id, index % 2, index // 2, cell.weight))
        layout.cells = cells
        layout.columns = 2
        return layout

    def _flash_message(self, message: str) -> None:
        self._flash = (message, time.monotonic() + 2.0)

    def _suspend_keys(self) -> _SuspendKeys:
        """跑 inquirer / ``input()`` 前把 tty 从 cbreak 恢复回 canonical。

        ``KeyReader`` 占着终端时直接弹选择框，按键会被两边抢，表现成“菜单里按回车没反应”。
        """
        return _SuspendKeys(self._keys)


class _SuspendKeys:
    """临时退出 raw 模式的上下文管理器（``keys`` 为 None 时是空操作）。"""

    def __init__(self, keys: KeyReader | None) -> None:
        self._keys = keys
        self._was_on = False

    def __enter__(self) -> _SuspendKeys:
        if self._keys is not None and self._keys._raw_on:  # noqa: SLF001
            self._keys.stop()
            self._was_on = True
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._was_on and self._keys is not None:
            self._keys.start()


_HELP_ROWS: tuple[tuple[str, str], ...] = (
    ("tab", "focus"),
    ("1-9", "jump"),
    ("j/k", "scroll_log"),
    ("g/G", "scroll_top"),
    ("/", "filter"),
    ("f", "freeze"),
    ("c", "clear"),
    ("p", "pause"),
    ("r", "refresh"),
    ("L", "layout"),
    ("o", "toggle_pane"),
    ("m", "menu"),
    (":", "palette"),
    ("v", "crash_detail"),
    ("?", "help"),
    ("q", "quit"),
)
