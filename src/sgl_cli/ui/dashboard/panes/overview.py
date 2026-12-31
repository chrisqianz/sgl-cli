"""``overview`` 预设的窗口：顶栏、吞吐双卡、资源、会话+延迟、最近请求。

设计取舍（与网页式看板对照后定的）：只做有真实数据源的部分——
Decode / Prefill 吞吐、KV 占用、显存与主机资源、延迟分位数、推断会话表。
sglang 不暴露逐层专家驻留与请求级账单，这两块不造假、不放。

所有 pane 遵循看板契约：数据可能全是 ``None``，渲染 ``—`` 而不是抛异常。
"""

from __future__ import annotations

import os
from typing import Any

from rich.console import Group
from rich.text import Text

from ....i18n import t
from ....metrics.sources import E2E_LATENCY, PROMPT_LATENCY, QUEUE_LATENCY
from ...common import human_bytes
from ...components import empty_hint, mini_table, title_text
from ...sparkline import bar, braille_chart, display_cells, pad_cells
from ..pane import RenderContext
from .perf import _fmt_duration, _gauge, _percentile_ms

_PERCENTILES = (0.5, 0.95, 0.99)


def _stack(*renderables: Any) -> Any:
    return Group(*[r for r in renderables if r is not None])


def _ratio(value: Any) -> float | None:
    """0-1 比例或百分数 → 0-1；缺失返回 ``None``。"""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return min(1.0, number if number <= 1.0 else number / 100.0)


def _big_number(value: Any) -> str:
    """大数字：>=100 用整数千分位，否则一位小数（98.9 / 1,523）。"""
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number != number:
        return "—"
    return f"{number:,.0f}" if number >= 100 else f"{number:.1f}"


def render_overview_header(ctx: RenderContext) -> Any:
    """顶栏：模型 · GPU · KV Tokens 进度条（状态栏已有运行状态，这里补硬件与 KV 容量）。"""
    handle = ctx.handle
    model = os.path.basename((getattr(handle, "model_path", "") or "").rstrip("/")) or "—"
    gpu = ctx.get("gpu")
    devices = list(getattr(gpu, "devices", None) or [])
    device_name = str(devices[0].get("name") or "") if devices else ""
    backend = str(getattr(gpu, "backend", "") or "")
    chips = Text()
    chips.append(model, style="bold")
    if device_name and device_name != "system-memory":
        chips.append(f"  ·  {device_name}", style="cyan")
    if backend:
        chips.append(f"  ·  {backend}", style="dim")

    loads = ctx.get("loads")
    prom = ctx.get("prometheus")
    used = _gauge(prom, "sglang:num_used_tokens")
    if used is None:
        used = getattr(loads, "num_used_tokens", None)
    total = getattr(loads, "max_total_tokens", None)
    ratio = None if not used or not total else min(1.0, float(used) / float(total))
    kv_line = Text()
    kv_line.append(pad_cells(t("field.kv_tokens"), 12), style="dim")
    counts = f"  {ctx.fmt(used, digits=0)} / {ctx.fmt(total, digits=0)}"
    # 条宽按计数实测扣位；prompt tok/s 只在放得下时追加，40 列窄窗不许折行。
    bar_width = max(6, min(40, ctx.width - 12 - display_cells(counts)))
    kv_line.append_text(bar(ratio, width=bar_width))
    kv_line.append(counts, style="white")
    prompt_tps = getattr(prom, "prompt_throughput", None)
    suffix = f"   {ctx.fmt(prompt_tps, digits=0)} tok/s"
    if (
        prompt_tps is not None
        and 12 + bar_width + display_cells(counts) + display_cells(suffix) <= ctx.width
    ):
        kv_line.append(suffix, style="blue")
    return _stack(title_text(t("pane.overview_header")), chips, kv_line)


def _throughput_card(
    ctx: RenderContext, *, value: Any, series_name: str, style: str, title_key: str
) -> Any:
    """吞吐大卡：大数字 + Peak 角标 + 全宽曲线（0 基准，不被自身最小值拉平）。"""
    series = ctx.series(series_name, 60)
    peak = max(series) if series else None
    count = f"{t('field.peak')} {ctx.fmt(peak, digits=0)}" if peak is not None else None
    header = title_text(t(title_key), count=count)
    body = Text()
    body.append(_big_number(value), style=f"bold {style}")
    body.append(" tok/s", style="dim")
    if len(series) >= 2:
        body.append("\n")
        # braille 折线高度随卡片高度增长（小窗保底 2 行、大窗上限 8 行）：
        # 全 0 底 + 尖峰时方块档只剩孤立柱子，点阵才有曲线感；卡片不再留大片空白。
        chart_height = max(2, min(8, ctx.height - 4))
        body.append_text(
            braille_chart(
                series,
                width=max(16, (ctx.width - 2) * 2),
                height=chart_height,
                style=style,
                absolute=True,
            )
        )
    elif value is None:
        body.append("\n")
        body.append(t("dashboard.metrics_off_hint"), style="yellow italic")
    return _stack(header, body)


def render_decode(ctx: RenderContext) -> Any:
    """Decode 吞吐大卡：generation throughput。"""
    return _throughput_card(
        ctx,
        value=getattr(ctx.get("prometheus"), "generation_throughput", None),
        series_name="gen_tps",
        style="green",
        title_key="pane.decode_throughput",
    )


def render_prefill(ctx: RenderContext) -> Any:
    """Prefill 吞吐大卡：prompt throughput。"""
    return _throughput_card(
        ctx,
        value=getattr(ctx.get("prometheus"), "prompt_throughput", None),
        series_name="prompt_tps",
        style="blue",
        title_key="pane.prefill_throughput",
    )


def _resource_row(label: str, ratio: float | None, right: str, ctx: RenderContext) -> Text:
    # 条宽按右值实测扣掉：固定 36 会把 ``30.0 GiB / 31.8 GiB`` 挤成省略号。
    # 条本身用 bar() 的细线（━/─），三排并排不抢眼。
    bar_width = max(6, min(36, ctx.width - 12 - 2 - display_cells(right)))
    line = Text()
    line.append(pad_cells(label, 12), style="dim")
    line.append_text(bar(ratio, width=bar_width))
    line.append(f"  {right}", style="white")
    return line


def render_resources(ctx: RenderContext) -> Any:
    """资源窗口：显存 / 主机内存 / CPU 三条水位（主机指标来自 psutil）。"""
    gpu = ctx.get("gpu")
    body = Text()
    vram_ratio = None
    if getattr(gpu, "memory_total", None):
        vram_ratio = _ratio((getattr(gpu, "memory_used", None) or 0.0) / float(gpu.memory_total))
    vram_right = (
        f"{human_bytes((getattr(gpu, 'memory_used', None) or 0.0) * 1024**2)}"
        f" / {human_bytes((getattr(gpu, 'memory_total', None) or 0.0) * 1024**2)}"
        if getattr(gpu, "memory_total", None)
        else "—"
    )
    body.append_text(_resource_row(t("field.vram"), vram_ratio, vram_right, ctx))
    body.append("\n")

    host_ratio = None
    if getattr(gpu, "host_memory_total", None):
        host_ratio = _ratio(
            (getattr(gpu, "host_memory_used", None) or 0.0) / float(gpu.host_memory_total)
        )
    host_right = (
        f"{human_bytes((getattr(gpu, 'host_memory_used', None) or 0.0) * 1024**2)}"
        f" / {human_bytes((getattr(gpu, 'host_memory_total', None) or 0.0) * 1024**2)}"
        if getattr(gpu, "host_memory_total", None)
        else "—"
    )
    body.append_text(_resource_row(t("field.host_ram"), host_ratio, host_right, ctx))
    body.append("\n")

    cores = getattr(gpu, "cpu_cores", None)
    cpu_pct = getattr(gpu, "cpu_percent", None)
    busy = None if cores is None or cpu_pct is None else int(round(float(cpu_pct) / 100.0 * cores))
    cpu_right = f"{busy} / {cores} {t('field.cores')}" if cores is not None else "—"
    body.append_text(
        _resource_row(
            t("field.cpu"), None if cpu_pct is None else float(cpu_pct) / 100.0, cpu_right, ctx
        )
    )
    if getattr(gpu, "available", False) is False and getattr(gpu, "error", None):
        body.append("\n")
        body.append(str(gpu.error), style="yellow italic")
    return _stack(title_text(t("pane.resources")), body)


def _latency_row(ctx: RenderContext, label: str, avg: Any, histogram: str) -> Text | None:
    """一行延迟：``avg · p50 · p95 · p99``；全空返回 ``None``。

    窄格子放不下四个数时从 p99 起往前丢，宁可少一个分位数也不折行——
    折行后下一行延迟被顶到面板外，看着像布局坏了。
    """
    prom = ctx.get("prometheus")
    avg_ms = None if avg is None else float(avg) * 1000.0
    percentiles = [
        f"p{int(q * 100)}={_fmt_duration(value)}"
        for q in _PERCENTILES
        if (value := _percentile_ms(prom, histogram, q)) is not None
    ]
    if avg_ms is None and not percentiles:
        return None
    head = pad_cells(label, 12) + f"avg {_fmt_duration(avg_ms) if avg_ms is not None else '—'}"
    while (
        percentiles and display_cells(head) + 2 + display_cells("  ".join(percentiles)) > ctx.width
    ):
        percentiles.pop()
    line = Text()
    line.append(pad_cells(label, 12), style="dim")
    line.append(f"avg {_fmt_duration(avg_ms) if avg_ms is not None else '—'}", style="white")
    if percentiles:
        line.append("  " + "  ".join(percentiles), style="dim")
    return line


def render_session_latency(ctx: RenderContext) -> Any:
    """会话 + KV + 延迟合并窗口：并发与 KV 占用在上，TTFT/E2E/Queue 分位数在下。"""
    loads = ctx.get("loads")
    prom = ctx.get("prometheus")
    header = title_text(t("pane.session_latency"))
    body = Text()
    running = getattr(loads, "num_running_reqs", None)
    waiting = getattr(loads, "num_waiting_reqs", None)
    if waiting is None:
        waiting = getattr(loads, "num_queue_reqs", None)
    body.append(
        f"{t('field.running')} {running if running is not None else '—'}"
        f"    {t('field.queue')} {waiting if waiting is not None else '—'}"
    )
    body.append("\n")

    usage = getattr(loads, "token_usage", None)
    if usage is None:
        usage = _gauge(prom, "sglang:token_usage")
    # 标签与条之间留一格、条宽按百分比留位：原来条直接贴标签、0% 顶到右缘。
    kv = Text()
    kv.append(pad_cells(t("pane.kv_cache"), 8), style="dim")
    kv.append(" ", style="dim")
    kv.append_text(bar(_ratio(usage), width=max(6, min(28, ctx.width - 8 - 1 - 5))))
    kv.append(f" {ctx.pct(usage)}", style="white")
    body.append_text(kv)
    body.append("\n")

    rows = (
        (t("field.ttft"), getattr(prom, "prompt_latency_avg", None), PROMPT_LATENCY),
        (t("field.e2e"), getattr(prom, "e2e_latency_avg", None), E2E_LATENCY),
        (t("field.queue_time"), getattr(prom, "queue_latency_avg", None), QUEUE_LATENCY),
    )
    shown = False
    for label, avg, histogram in rows:
        line = _latency_row(ctx, label, avg, histogram)
        if line is not None:
            body.append_text(line)
            body.append("\n")
            shown = True
    if not shown:
        body.append(t("dashboard.metrics_off_hint"), style="yellow italic")
    return _stack(header, body)


def render_recent_requests(ctx: RenderContext) -> Any:
    """最近请求表：SessionTracker 的推断会话行（sglang 无请求级账单，如实标注）。"""
    tracker = ctx.get("sessions")
    # 刚结束的请求也要留痕：只取活跃行时，服务一空闲第四排就是空表。
    # 行数随面板高度变化：矮窗先保数据行（标题+表头+1 行 = 3 内容行），
    # 够高时才把脚注也放进同一面板；大窗可显示更多历史会话而不是留空白。
    content_h = max(3, ctx.height - 2)
    if content_h >= 5:
        limit = content_h - 3  # 标题 + 表头 + 行 + 推断脚注正好填满
    else:
        limit = max(1, content_h - 2)  # 矮窗优先给数据行，暂不放脚注
    rows = list(tracker.rows(limit=limit, include_idle=True)) if hasattr(tracker, "rows") else []
    header = title_text(t("pane.recent_requests"))
    if not rows:
        return _stack(header, empty_hint(t("pane.recent_requests_empty")))
    table = mini_table(
        [
            t("field.age"),
            t("field.sid"),
            t("field.state"),
            t("field.phase"),
            "tok",
            t("field.source"),
        ],
        [
            [
                ctx.age(getattr(row, "started_at", None)),
                str(getattr(row, "sid", "?")),
                str(getattr(row, "state", "—")),
                str(getattr(row, "phase", None) or "—"),
                ctx.fmt(getattr(row, "tokens_est", None), digits=0),
                str(getattr(row, "source", "inferred")),
            ]
            for row in rows
        ],
    )
    if content_h >= 5:
        note = Text(t("pane.session_inferred"), style="dim italic")
        return _stack(header, table, note)
    return _stack(header, table)
