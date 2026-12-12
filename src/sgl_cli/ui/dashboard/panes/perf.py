"""性能类小窗口：吞吐、延迟、KV Cache、GPU。

这些 pane 的共同约束：任何一项指标都可能是 ``None``（服务端没开 ``--enable-metrics``、
或该版本没有这个字段）。所以每个 pane 都要在"全空"时给出可读提示，而不是渲染出一屏 ``—``。
"""

from __future__ import annotations

from typing import Any

from rich.console import Group
from rich.text import Text

from ....i18n import t
from ....metrics.sources import E2E_LATENCY, PROMPT_LATENCY, QUEUE_LATENCY
from ...common import human_bytes
from ...components import empty_hint, title_text
from ...sparkline import bar, delta_indicator, display_cells, gauge_row, pad_cells, sparkline
from ..pane import RenderContext

# 延迟分位数：直方图名 → 展示名（i18n key 复用 field.*）
_PERCENTILES = (0.5, 0.95, 0.99)


def _stack(*renderables: Any) -> Any:
    return Group(*[r for r in renderables if r is not None])


def _metric_row(
    name: str, value: Any, *, series: list[float], ctx: RenderContext, style: str = "cyan"
) -> Text:
    """一行 ``指标名  当前值  迷你趋势``，三个性能 pane 共用。"""
    line = Text()
    line.append(pad_cells(name, 18), style="dim")
    line.append(f"{value:>10}")
    if len(series) >= 2:
        line.append(" ")
        line.append_text(sparkline(series, width=max(8, min(24, ctx.width - 34)), style=style))
    return line


def render_throughput(ctx: RenderContext) -> Any:
    """吞吐窗口：输入 / 输出 / 请求 t/s，带涨跌箭头（与 10s 前的自己比）。"""
    prom = ctx.get("prometheus")
    gen = ctx.fmt(ctx.latest("gen_tps"), digits=0)
    header = title_text(t("pane.throughput"), count=f"{gen} t/s")

    lines = [
        _metric_row(
            t("field.output_throughput"),
            ctx.fmt(getattr(prom, "generation_throughput", None), digits=0),
            series=ctx.series("gen_tps", 40),
            ctx=ctx,
            style="green",
        ),
        _metric_row(
            t("field.input_throughput"),
            ctx.fmt(getattr(prom, "prompt_throughput", None), digits=0),
            series=ctx.series("prompt_tps", 40),
            ctx=ctx,
            style="blue",
        ),
        _metric_row(
            t("field.request_throughput"),
            ctx.fmt(getattr(prom, "request_throughput", None), digits=2),
            series=ctx.series("req_tps", 40),
            ctx=ctx,
            style="magenta",
        ),
    ]
    body = Text()
    for line in lines:
        body.append_text(line)
        body.append("\n")

    series = ctx.series("gen_tps", 40)
    if len(series) >= 2:
        body.append_text(delta_indicator(series[-1], series[0], better_when_lower=False, digits=0))
        body.append(f"  {t('dashboard.window_10s')}", style="dim")
    if getattr(prom, "degraded", False) or not series:
        body.append("\n")
        body.append(t("dashboard.metrics_off_hint"), style="yellow italic")
    return _stack(header, body)


def _fmt_duration(ms: float) -> str:
    """毫秒计时：过一秒就换秒 —— 40 列宽的格子里 ``p99=14,427`` 会折到下一行。"""
    if ms >= 1000:
        return f"{ms / 1000:.2f}s"
    return f"{ms:.0f}ms"


def render_latency(ctx: RenderContext) -> Any:
    """延迟窗口：TTFT / E2E / 排队 的平均值与 p50/p95/p99。

    平均值来自 ``/metrics`` 的 sum/count 差分；分位数来自直方图桶（服务端没开
    ``--enable-metrics`` 时整块为空，此时明确提示而不是显示 0。
    """
    prom = ctx.get("prometheus")
    header = title_text(t("pane.latency"))
    body = Text()

    rows = (
        (t("field.ttft"), getattr(prom, "prompt_latency_avg", None), "ttft_ms", PROMPT_LATENCY),
        (t("field.e2e"), getattr(prom, "e2e_latency_avg", None), "e2e_ms", E2E_LATENCY),
        (
            t("field.queue_time"),
            getattr(prom, "queue_latency_avg", None),
            "queue_ms",
            QUEUE_LATENCY,
        ),
    )
    shown = 0
    for label, avg, series_name, histogram in rows:
        avg_ms = None if avg is None else float(avg) * 1000.0
        percentiles: list[str] = []
        for q in _PERCENTILES:
            value = _percentile_ms(prom, histogram, q)
            if value is not None:
                percentiles.append(f"p{int(q * 100)}={_fmt_duration(value)}")
        if avg_ms is None and not percentiles:
            continue
        shown += 1
        body.append(pad_cells(label, 12), style="dim")
        avg_text = _fmt_duration(avg_ms) if avg_ms is not None else t("common.n_a")
        body.append(f"avg {avg_text:>6}")
        # 宽格子把分位数接在 avg 同一行（延迟窗口独占一排时可以省下 3 行，
        # 矮面板才不会把「排队时间」那行挤出边框）；窄格子放不下就换一行，
        # 再放不下才按 p50 → p95 → p99 截尾。绝不靠终端折行。
        pct_line = " ".join(percentiles)
        base_used = display_cells(body.plain.rsplit("\n", 1)[-1])
        pct_inline = bool(pct_line) and base_used + 2 + display_cells(pct_line) <= ctx.width - 1
        if pct_inline:
            body.append("  " + pct_line, style="dim")
        series = ctx.series(series_name, 30)
        used = display_cells(body.plain.rsplit("\n", 1)[-1])
        spark_room = max(0, ctx.width - 2 - used)
        if len(series) >= 2 and spark_room >= 8:
            body.append(" ")
            body.append_text(sparkline(series, width=min(18, spark_room - 1), style="yellow"))
        if pct_line and not pct_inline:
            body.append("\n")
            line = pct_line
            if display_cells(line) > ctx.width - 1:
                kept: list[str] = []
                for part in percentiles:
                    trial = " ".join([*kept, part])
                    if display_cells(trial) > ctx.width - 1:
                        break
                    kept.append(part)
                line = " ".join(kept)
            body.append(line, style="dim")
        body.append("\n")

    if not shown:
        body.append(t("dashboard.metrics_off_hint"), style="yellow italic")
    return _stack(header, body)


def render_kv_cache(ctx: RenderContext) -> Any:
    """KV Cache 窗口：占用条 + 容量 + 前缀命中。

    KV 占用是 SGLang 最先出问题的地方（打满即触发 retract / 排队），所以这里用
    颜色阈值而不是数字当主视觉：>85% 直接变红。
    """
    loads = ctx.get("loads")
    prom = ctx.get("prometheus")
    # token_usage 优先取 /v1/loads（权威值），拿不到再用 /metrics 的 gauge
    usage = getattr(loads, "token_usage", None)
    if usage is None:
        usage = _gauge(prom, "sglang:token_usage") or ctx.latest("token_usage")
    ratio = (
        None if usage is None else min(1.0, float(usage) if usage <= 1.0 else float(usage) / 100.0)
    )

    header = title_text(t("pane.kv_cache"), count=ctx.pct(usage))
    body = Text()
    body.append_text(bar(ratio, width=max(10, min(28, ctx.width - 16))))
    body.append(f" {ctx.pct(usage)}")
    body.append("\n")

    # 这些字段不在 /v1/loads 里，只能从 gauges 拿（没开 --enable-metrics 时全空）
    rows = [
        (t("field.num_used_tokens"), ctx.fmt(_gauge(prom, "sglang:num_used_tokens"), digits=0)),
        (
            t("field.max_total_num_tokens"),
            ctx.fmt(getattr(loads, "max_total_tokens", None), digits=0),
        ),
        (t("field.swa_token_usage"), ctx.pct(_gauge(prom, "sglang:swa_token_usage"))),
        (t("field.mamba_usage"), ctx.pct(_gauge(prom, "sglang:mamba_usage"))),
        (t("field.cache_hit_rate"), ctx.pct(_gauge(prom, "sglang:cache_hit_rate"))),
    ]
    for label, value in rows:
        if value in (None, "", "—"):
            continue
        body.append(pad_cells(label, 22), style="dim")
        body.append(str(value))
        body.append("\n")

    series = ctx.series("token_usage", 40)
    if len(series) >= 2:
        body.append_text(sparkline(series, width=max(12, min(28, ctx.width - 12)), style="magenta"))
    if usage is None:
        body.append(t("dashboard.no_data"), style="dim")
    return _stack(header, body)


def render_gpu(ctx: RenderContext) -> Any:
    """GPU 窗口：利用率 / 显存 / 温度 / 功耗 四合一；后端不可用时说明原因。"""
    gpu = ctx.get("gpu")
    if gpu is None or not getattr(gpu, "available", False):
        reason = getattr(gpu, "error", None) if gpu is not None else None
        return _stack(
            title_text(t("pane.gpu")),
            empty_hint(reason or t("dashboard.no_gpu")),
        )

    devices = list(getattr(gpu, "devices", []) or [])
    header = title_text(t("pane.gpu"), count=f"{getattr(gpu, 'backend', '?')}·{len(devices)}")
    body = Text()
    for device in devices[:4]:
        _device_line(body, device, ctx)
    _gpu_totals(body, gpu, devices, ctx)
    series = ctx.series("gpu_util", 40)
    # 矮格子里利用率曲线是第一个该让位的 —— 留着它会把功耗行挤出面板。
    if len(series) >= 2 and ctx.height >= 10 and ctx.width >= 20:
        body.append("\n")
        body.append_text(sparkline(series, width=max(12, min(30, ctx.width - 12)), style="green"))
    return _stack(header, body)


def _device_line(body: Text, device: dict[str, Any], ctx: RenderContext) -> None:
    """一行单卡：``[0] 名字 ▓▓▓▓ 87% 24GiB/32GiB 61°C 320W``。

    任何一个维度都可能读不到（老驱动 / MIG），读不到就整段不写 —— 打 ``0°C``
    比打 ``—`` 更坑，因为用户分不清“凉”和“没传感器”。

    窄格子里的规矩：名字先让位给利用率条；显存/功耗第一行放不下就换第二行——
    宁可多占一行，也绝不折行（折行会让同排下张卡的位置飘掉）。
    """
    budget = max(12, ctx.width - 2)
    util = _num(device.get("utilization"))
    used = _num(device.get("memory_used"))
    total = _num(device.get("memory_total"))
    temp = _num(device.get("temperature"))
    power = _num(device.get("power_w"))

    line = Text()
    line.append(f"[{device.get('index', '?')}] ", style="dim")
    name = str(device.get("name", "") or "")
    name_seg = f"{name[:16]:<16} " if name else ""
    # 名字是锦上添花，先给利用率条留出至少 6 格
    if name_seg and display_cells(line.plain) + display_cells(name_seg) + 11 <= budget:
        line.append(name_seg, style="dim")
    if util is None:
        line.append(" " + t("common.n_a"), style="dim")
    else:
        bar_w = max(6, min(16, budget - display_cells(line.plain) - 5))
        line.append_text(bar(util / 100.0, width=bar_w))
        line.append(f" {util:.0f}%")

    temp_seg = f"  {temp:.0f}°C" if temp is not None else ""
    mem_seg = ""
    if used is not None:
        # sources.py 里显存单位是 MiB
        mem_seg = f"  {human_bytes(used * 1024**2)}"
        if total:
            mem_seg += f"/{human_bytes(total * 1024**2)}"
    power_seg = f"  {power:.0f}W" if power is not None else ""

    def try_append(segment: str, style: str = "dim") -> bool:
        if not segment:
            return True
        if display_cells(line.plain) + display_cells(segment) <= budget:
            line.append(segment, style=style)
            return True
        return False

    try_append(temp_seg, style=_temp_style(temp) if temp is not None else "dim")
    placed_mem = try_append(mem_seg)
    placed_power = try_append(power_seg)
    body.append_text(line)
    body.append("\n")

    if (not placed_mem or not placed_power) and (mem_seg or power_seg):
        second = Text()
        for segment in (mem_seg, power_seg):
            if segment and display_cells(second.plain) + display_cells(segment) <= budget:
                second.append(segment.strip() + "  ", style="dim")
        if second.plain:
            body.append_text(second)
            body.append("\n")


def _gpu_totals(body: Text, gpu: Any, devices: list[dict[str, Any]], ctx: RenderContext) -> None:
    """汇总区：整体显存条 + 峰值温度 + 总功耗。只有 psutil 傅底时只剩显存条。"""
    ratio = getattr(gpu, "memory_ratio", None)
    if ratio is not None:
        body.append_text(
            gauge_row(
                t("system.memory"),
                ratio,
                label_width=10,
                bar_width=max(6, min(24, ctx.width - 19)),
                right=ctx.pct(ratio),
                right_width=5,
            )
        )
        body.append("\n")
    temps = [v for v in (_num(d.get("temperature")) for d in devices) if v is not None]
    if temps:
        peak = max(temps)
        body.append(f"{pad_cells(t('field.temperature'), 12)}{peak:.0f}°C", style=_temp_style(peak))
        body.append(f" ({t('field.temperature_peak')})", style="dim")
        body.append("\n")
    powers = [v for v in (_num(d.get("power_w")) for d in devices) if v is not None]
    if powers:
        body.append(f"{pad_cells(t('field.power'), 12)}{sum(powers):.0f}W")
        body.append(f" ({t('field.power_total')})", style="dim")
        body.append("\n")


def _temp_style(temp: float) -> str:
    """温度颜色阈值：与 :mod:`.alerts` 的 ``TEMP_WARN`` / ``TEMP_BAD`` 同源。"""
    if temp >= 95:
        return "red"
    return "yellow" if temp >= 85 else "dim"


def _num(value: Any) -> float | None:
    """安全转 float：读不懂（``[N/A]`` / ``"nan"`` / ``None``）就当没有这个指标。

    这些值来自 ``pynvml`` / ``nvidia-smi``，老驱动与 MIG 下经常缺字段，
    而 pane 的契约是不抛异常、也不把缺失说成 0。
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return None if number != number else number


def _percentile_ms(prom: Any, histogram: str, q: float) -> float | None:
    """从直方图桶取分位数（秒→毫秒）。没有桶 / 采样器不支持时返回 ``None``。"""
    if prom is None:
        return None
    try:
        value = prom.percentile(histogram, q)
    except Exception:  # noqa: BLE001 - 直方图缺失是常态，不是错误
        return None
    return None if value is None else float(value) * 1000.0


def _gauge(prom: Any, name: str) -> float | None:
    """取一个 gauges 里的瞬时值（``cache_hit_rate`` 等），带 0-1 归一化的容忍。"""
    gauges = getattr(prom, "gauges", None) or {}
    value = gauges.get(name)
    return None if value is None else float(value)
