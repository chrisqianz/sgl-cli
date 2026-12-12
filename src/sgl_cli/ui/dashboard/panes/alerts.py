"""告警窗口：把散在各界面的异常收成一条可读的清单。

两条设计约束：

1. **规则无状态**。需要「持续」才报的条件（排队积压、KV 打满）用
   :class:`~sgl_cli.metrics.history.MetricHistory` 的最近若干帧判定，而不是在
   pane 里存上一帧的值 —— pane 必须是纯函数（同帧多次重绘结果一致），否则
   ``v`` 崩溃视图与 ``--once`` 快照都会拿到不一样的内容。
2. **一切正常也要出声**。全绿时输出一行「无告警 + 关键数字」，否则用户分不清
   「没有异常」和「这个窗口坏了」。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rich.console import Group
from rich.text import Text

from ....i18n import t
from ...components import title_text
from ..pane import RenderContext


def _stack(*renderables: Any) -> Any:
    """把若干可渲染对象竖着拼一起（rich Group 的短别名，同 load/perf）。"""
    return Group(*[r for r in renderables if r is not None])


# 阈值集中在这里：调一次就行，不要散到各个判断里
KV_WARN = 0.70
KV_BAD = 0.85
KV_SUSTAIN = 3  # 连续几帧才算"真的打满"，避免单帧毛刺
QUEUE_WARN = 1
QUEUE_BAD = 8
QUEUE_SUSTAIN = 4  # 排队要连续这么多帧非零才报，否则一闪一闪没法看
TEMP_WARN = 85.0
TEMP_BAD = 95.0
GPU_SATURATED = 95.0
CACHE_HIT_LOW = 0.30

_SEVERITY_ORDER = {"bad": 0, "warn": 1, "info": 2, "ok": 3}
_STYLE = {"bad": "red", "warn": "yellow", "info": "cyan", "ok": "green"}
_MARK = {"bad": "✗", "warn": "!", "info": "·", "ok": "✓"}


@dataclass
class Alert:
    """一条告警。``severity`` ∈ ``bad`` / ``warn`` / ``info`` / ``ok``。"""

    severity: str
    text: str
    rank: int = 0

    def sort_key(self) -> tuple[int, int]:
        return (_SEVERITY_ORDER.get(self.severity, 9), self.rank)


def _as_float(value: Any) -> float | None:
    """安全转 float。

    这里的数字全部来自服务端（``/v1/loads`` 的 JSON 与 ``/metrics`` 的文本），
    旧版 sglang 会把它们写成 ``"nan"`` / ``"1.5e3"`` / 空串；pane 的契约是
    **不抛异常**，所以宁可用一个宽容的转换器，读不懂就当没有这个指标。
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return None if number != number else number  # NaN → None


def collect(ctx: RenderContext) -> list[Alert]:
    """跑一遍全部规则，返回排好序的告警清单（可能只有 ``ok`` 那一条）。"""
    alerts: list[Alert] = []
    loads = ctx.get("loads")
    prom = ctx.get("prometheus")
    gpu = ctx.get("gpu")

    if ctx.handle is None:
        return [Alert("bad", t("alert.server_stopped"), 0)]

    # ---- 采集面本身坏了：比任何业务告警都优先 ----
    if loads is None or getattr(loads, "error", None):
        reason = getattr(loads, "error", None) if loads is not None else t("common.no_data")
        alerts.append(Alert("bad", t("alert.loads_error", error=reason), 1))
    if getattr(loads, "degraded", False):
        alerts.append(Alert("info", t("alert.loads_degraded"), 2))

    metrics_off = (
        prom is None
        or bool(getattr(prom, "error", None))
        or not (getattr(prom, "counters", None) or getattr(prom, "gauges", None))
    )
    if metrics_off:
        # 不说"出错了"：/metrics 没开是常态，要说的是"因此你看不到什么"
        alerts.append(Alert("info", t("alert.metrics_off"), 3))

    running = getattr(loads, "num_running_reqs", None) if loads is not None else None
    busy = (running or 0) > 0

    # ---- 排队积压：要连续几帧才报 ----
    queue = _as_float(getattr(loads, "num_queue_reqs", None) if loads is not None else None)
    if queue is None:
        queue = _as_float(ctx.latest("queue"))
    if queue is not None and queue >= QUEUE_WARN:
        recent = [
            v for v in (_as_float(x) for x in ctx.series("queue", QUEUE_SUSTAIN)) if v is not None
        ]
        sustained = len(recent) >= QUEUE_SUSTAIN and all(v >= QUEUE_WARN for v in recent)
        if sustained or len(recent) < QUEUE_SUSTAIN:
            severity = "bad" if queue >= QUEUE_BAD else "warn"
            alerts.append(Alert(severity, t("alert.queue_backlog", queue=int(queue)), 10))

    # ---- KV Cache：打满会直接触发 retract / 排队 ----
    usage = _as_float(getattr(loads, "token_usage", None) if loads is not None else None)
    if usage is None:
        usage = _as_float(ctx.latest("token_usage"))
    if usage is not None:
        ratio = usage if usage <= 1.0 else usage / 100.0
        recent = [
            v
            for v in (_as_float(x) for x in ctx.series("token_usage", KV_SUSTAIN))
            if v is not None
        ]
        steady = len(recent) < KV_SUSTAIN or all(
            v >= (KV_BAD if ratio >= KV_BAD else KV_WARN) for v in recent
        )
        if ratio >= KV_BAD and steady:
            alerts.append(Alert("bad", t("alert.kv_full", pct=ctx.pct(ratio)), 11))
        elif ratio >= KV_WARN and steady:
            alerts.append(Alert("warn", t("alert.kv_high", pct=ctx.pct(ratio)), 12))

    # ---- 抢占：累计值，措辞必须说清是"自启动以来" ----
    counters = dict(getattr(prom, "counters", None) or {})
    retracted = _as_float(counters.get("sglang:num_retracted_requests_total"))
    if retracted and retracted > 0:
        alerts.append(Alert("warn", t("alert.retracted", count=int(retracted)), 13))

    # ---- 前缀命中率偏低（只在真有流量时报，否则空载时 0% 是噪声）----
    hit = _as_float(getattr(loads, "cache_hit_rate", None) if loads is not None else None)
    if hit is None:
        hit = _as_float((getattr(prom, "gauges", None) or {}).get("sglang:cache_hit_rate"))
    if busy and hit is not None and hit < CACHE_HIT_LOW:
        alerts.append(Alert("info", t("alert.cache_hit_low", pct=ctx.pct(hit)), 14))

    # ---- GPU：温度 / 满载 / 后端缺失 ----
    if gpu is not None and getattr(gpu, "available", False):
        for device in list(getattr(gpu, "devices", []) or [])[:8]:
            temp = _as_float(device.get("temperature"))
            if temp is not None and temp >= TEMP_WARN:
                severity = "bad" if temp >= TEMP_BAD else "warn"
                alerts.append(
                    Alert(
                        severity,
                        t(
                            "alert.gpu_hot",
                            index=device.get("index", "?"),
                            temp=f"{temp:.0f}",
                        ),
                        20,
                    )
                )
        util = _as_float(getattr(gpu, "average_utilization", None))
        if util is not None and util >= GPU_SATURATED:
            alerts.append(Alert("info", t("alert.gpu_saturated", pct=ctx.pct(util)), 21))
    elif gpu is not None and not getattr(gpu, "available", False):
        alerts.append(Alert("info", t("alert.gpu_missing"), 22))

    if not any(a.severity != "info" for a in alerts):
        alerts.append(
            Alert(
                "ok",
                t("alert.none", running=ctx.fmt(running, digits=0)),
                90,
            )
        )
    alerts.sort(key=lambda a: a.sort_key())
    return alerts


def render_alerts(ctx: RenderContext) -> Any:
    """告警窗口：一屏列出当前异常，无异常时给出「一切正常」+ 关键数字。"""
    alerts = collect(ctx)
    bad = sum(1 for a in alerts if a.severity == "bad")
    warn = sum(1 for a in alerts if a.severity == "warn")
    count = f"{bad}✗ {warn}!" if (bad or warn) else "✓"
    body = Text()
    # 高度不够时优先显示最严重的，尾部注明还剩几条，别静默截断
    budget = max(1, ctx.height - 3)
    shown = alerts[:budget]
    for alert in shown:
        body.append(f"{_MARK[alert.severity]} ", style=f"bold {_STYLE[alert.severity]}")
        body.append(alert.text, style=_STYLE[alert.severity] if alert.severity != "ok" else "green")
        body.append("\n")
    if len(alerts) > len(shown):
        body.append(t("alert.more", count=len(alerts) - len(shown)), style="dim")
    # 必须返回**单个** renderable：app.py 拿返回值直接进 Panel，裸元组会在
    # 富渲染的 measure 阶段炸 NotRenderableError（真机看板崩过的那次）。
    return _stack(title_text(t("pane.alerts"), count=count), body)
