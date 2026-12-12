"""负载类小窗口：会话、并发、调度器。

三个 pane 共用同一份 ``loads`` + ``events``，但关注点不同：
``session`` 看"谁在跑"，``concurrency`` 看"跑了多少 / 排了多少"，
``scheduler`` 看"引擎自己的节律"（prefill/decode 批次、抢占、重算）。
"""

from __future__ import annotations

from typing import Any

from rich.text import Text
from rich.tree import Tree

from ....i18n import t
from ...components import empty_hint, mini_table, title_text
from ...sparkline import gauge_row, mini_bars, sparkline, traffic_light
from ..pane import RenderContext

# 会话状态 → 信号灯，让"卡住的会话"在一堆行里跳出来
_STATE_LIGHT = {
    "active": "ok",
    "draining": "warn",
    "idle": "unknown",
    "aborted": "bad",
}


def _phase_cell(row: Any) -> Text:
    """``● decode``：状态灯与阶段合成一列，省下的列宽留给 SID。"""
    text = Text()
    text.append_text(traffic_light(_STATE_LIGHT.get(str(getattr(row, "state", "")), "unknown")))
    text.append(" ")
    text.append(str(getattr(row, "phase", "") or "—"), style="dim")
    return text


def _compact(value: Any) -> str:
    """tokens 用紧凑单位：``82,400`` 在窄格子里会挤掉别列。"""
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number >= 1_000_000:
        return f"{number / 1e6:.1f}M"
    if number >= 10_000:
        return f"{number / 1e3:.1f}k"
    return f"{number:,.0f}"


def _session_rows(ctx: RenderContext) -> list[Any]:
    """取会话行。兼容 ``frame_data["sessions"]`` 是 list 或 tracker 两种形态。"""
    rows = ctx.get("sessions")
    if rows is None and ctx.handle is not None:
        tracker = getattr(ctx.handle, "sessions", None)
        rows = tracker.rows() if tracker is not None else []
    if hasattr(rows, "rows"):
        rows = rows.rows()  # type: ignore[union-attr]
    return list(rows or [])


def render_session(ctx: RenderContext) -> Any:
    """会话窗口：推断出的活动会话 + 服务端自报的流式会话数。

    诚实性要求：SGLang 不暴露请求级会话表，行是**推断**的，所以每行带 ``source``，
    并在标题里注明推断口径，避免用户把这里当权威账单看。
    """
    rows = _session_rows(ctx)
    loads = ctx.get("loads")
    gauges = dict(getattr(ctx.get("prometheus"), "gauges", None) or {})
    # 流式会话数是条件指标（要 --enable-streaming-session），只能从 /metrics 拿
    streaming = _count_of(loads, gauges, "num_streaming_sessions")

    header = Text()
    header.append(t("pane.session") + " ", style="bold")
    header.append(f"· {len(rows)}")
    if streaming is not None:
        header.append(f"  {t('field.num_streaming_sessions')}={streaming}", style="dim")
    if not rows:
        return _stack(header, empty_hint(t("pane.session_empty")))

    # 6 列在 ~40 列宽的格子里表头会折成两行（「会话 ID」→「会话」/「ID」），
    # 数据行也跟着折行 —— 真机看起来就是表头错位。合并成 4 列：
    # 状态灯并入阶段、tok 用紧凑单位、丢弃恒为推断的 src 列（脚注已说明口径）。
    table = mini_table(
        [t("field.sid"), t("field.phase"), "tok", t("field.age")],
        [
            [
                str(getattr(row, "sid", "?")),  # 列宽自带省略号，真 sid 只有 s0001 这么长
                _phase_cell(row),
                _compact(getattr(row, "tokens_est", None)),
                ctx.age(getattr(row, "started_at", None)),
            ]
            for row in rows[: max(3, min(12, ctx.height - 12))]
        ],
    )
    note = Text(t("pane.session_inferred"), style="dim italic")
    return _stack(header, table, note)


def render_concurrency(ctx: RenderContext) -> Any:
    """并发窗口：运行 / 排队 / 等待 三条队列 + 运行数趋势。

    排队持续非零 = 服务端已经饱和，这是最有价值的一屏，因此给排队行单独配色阈值。
    """
    loads = ctx.get("loads")
    gauges = dict(getattr(ctx.get("prometheus"), "gauges", None) or {})
    running = _count_of(loads, gauges, "num_running_reqs")
    queue = _count_of(loads, gauges, "num_queue_reqs")
    waiting = _count_of(loads, gauges, "num_waiting_reqs")
    unreceived = _count_of(loads, gauges, "num_unreceived_reqs")
    capacity = getattr(loads, "max_running_requests", None) if loads is not None else None

    body = Text()
    body.append_text(title_text(t("pane.concurrency"), count=ctx.fmt(running, digits=0)))
    body.append("\n")
    ratio = None
    if running is not None and capacity:
        ratio = min(1.0, running / float(capacity))
    rows: tuple[tuple[str, int | None, float | None, str | None], ...] = (
        (t("field.num_running_reqs"), running, ratio, None),
        (
            t("field.num_queue_reqs"),
            queue,
            None if queue is None else min(1.0, queue / 32.0),
            "red" if (queue or 0) > 0 else "green",
        ),
        (
            t("field.num_waiting_reqs"),
            waiting,
            None if waiting is None else min(1.0, waiting / 32.0),
            None,
        ),
        (
            t("field.num_unreceived_reqs"),
            unreceived,
            None if unreceived is None else min(1.0, unreceived / 32.0),
            None,
        ),
    )
    for index, (label, _value, bar_ratio, style) in enumerate(rows):
        if index:
            body.append("\n")
        body.append_text(
            gauge_row(
                label,
                bar_ratio,
                label_width=12,
                # 条宽跟着格子走：宽终端只刻 12 格是浪费，窄格子则不能溢出。
                # 12(标签) + 1 + 条 + 1 + 5(右值) ≤ ctx.width
                bar_width=max(6, min(24, ctx.width - 19)),
                right=ctx.fmt(_value, digits=0),
                right_width=5,
                style=style,
            )
        )

    series = ctx.series("running", 40)
    if len(series) >= 2:
        body.append("\n")
        body.append_text(sparkline(series, width=max(12, ctx.width - 20), style="cyan"))
    if capacity:
        body.append("\n")
        body.append(
            f"{t('field.max_running_requests')}: {ctx.fmt(capacity, digits=0)}", style="dim"
        )
    if running is None and queue is None and waiting is None and unreceived is None:
        body.append("\n")
        body.append(t("dashboard.no_data"), style="dim")
    return body


def render_scheduler(ctx: RenderContext) -> Any:
    """调度器窗口：prefill/decode 批次节律 + 服务端自报的分桶计数。

    ``mini_bars`` 的疏密能一眼看出引擎是"稳定解码"还是"卡在 prefill 抖动"。
    """
    events = ctx.get("events") or []
    loads = ctx.get("loads")
    prom = ctx.get("prometheus")

    body = Text()
    body.append_text(title_text(t("pane.scheduler")))
    body.append("\n")

    # 窗口里混着 milestone/session 事件，它们不是批次，进柱图会把节律稀释成平线
    batches = [e for e in events if getattr(e, "kind", None) == "batch"][-40:]
    bars = [float(e.fields.get("new_seq_tokens", 1) if e.fields else 1) for e in batches]
    if bars:
        prefill = sum(1 for e in batches if getattr(e, "phase", None) == "prefill")
        decode = sum(1 for e in batches if getattr(e, "phase", None) == "decode")
        body.append_text(mini_bars(bars, width=max(12, ctx.width - 18), threshold=None))
        body.append("\n")
        body.append(
            f"prefill {prefill} · decode {decode} · {t('field.last_event')} {ctx.age(batches[-1].timestamp)}",
            style="dim",
        )
    else:
        body.append(t("pane.scheduler_idle"), style="dim")

    # 分桶计数：只挑非零的显示，全零时不占版面
    extras = _scheduler_extras(loads, prom)
    if extras:
        tree = Tree(t("pane.scheduler_buckets"))
        for attr, value in extras[:6]:
            digits = 0 if attr.startswith(("queue_", "num_", "retracted")) else 1
            tree.add(f"{t(f'field.{attr}')} {ctx.fmt(value, digits=digits)}")
        return _stack(body, tree)
    return body


def _count_of(loads: Any, gauges: dict[str, float], attr: str) -> int | None:
    """先取快照字段，没有再回落到 /metrics 的同名 gauge。

    两个来源都可能缺：``/v1/loads`` 开了 msgspec ``omit_defaults``（0 值字段根本不
    出现），``/metrics`` 要 ``--enable-metrics``。都没有时返回 None，让 ``gauge_row``
    打「n/a」而不是画一条空条（空条会被读成占用 0，是危险的误读）。
    """
    value = getattr(loads, attr, None) if loads is not None else None
    if value is None:
        value = gauges.get(f"sglang:{attr}")
    return None if value is None else int(value)


def _scheduler_extras(loads: Any, prom: Any) -> list[tuple[str, float]]:
    """调度器窗口的附加计数。

    名字全部来自 /v1/loads 的 ``queues`` 分节与 /metrics 的真实 gauge（在 sglang
    ``srt/observability/metrics_collector.py`` 里逐个核过）；引擎自报的瞬时口径
    比日得推断可信，有就摆上去。
    """
    extras: list[tuple[str, float]] = []
    seen: set[str] = set()

    def add(key: str, value: Any) -> None:
        """按**标签**去重，不是按键名。

        ``queue_retracted``（来自 /v1/loads）与 ``num_retracted_requests_total``
        （来自 /metrics）是两个键、同一个标签；只按键名去重的话同一行会出现两次。
        """
        if not value:
            return
        label = t(f"field.{key}")
        if label in seen:
            return
        seen.add(label)
        extras.append((key, float(value)))

    queues = dict(getattr(loads, "queues", None) or {}) if loads is not None else {}
    for key in ("waiting", "grammar", "paused", "retracted", "prealloc_ready"):
        add(f"queue_{key}", queues.get(key))
    for key in ("gen_throughput", "cache_hit_rate", "scheduler_utilization"):
        add(key, getattr(loads, key, None) if loads is not None else None)
    # 抢占 / 中止只出现在 /metrics 计数器里
    gauges = dict(getattr(prom, "gauges", None) or {})
    counters = dict(getattr(prom, "counters", None) or {})
    for gauge_name, key in (
        ("sglang:num_grammar_queue_reqs", "num_grammar_queue_reqs"),
        ("sglang:num_paused_reqs", "num_paused_reqs"),
        ("sglang:num_retracted_requests_total", "retracted"),
    ):
        add(key, gauges.get(gauge_name, counters.get(gauge_name)))
    return extras


def _stack(*renderables: Any) -> Any:
    """把若干可渲染对象竖着拼一起（rich Group 的短别名）。"""
    from rich.console import Group

    return Group(*[r for r in renderables if r is not None])
