"""告警窗口的规则表。

这里测的是**判定**而不是像素：``collect()`` 是纯函数，给它什么帧就该出什么清单。
两条最容易写错、也最容易被后来者改坏的语义专门立测：

* 抖动不该报警 —— 需要「持续」的条件走 :class:`MetricHistory`，看最近若干帧。
* 一切正常时也要有一条 ``ok``，否则用户分不清「没问题」和「这窗口坏了」。
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from sgl_cli.i18n import t
from sgl_cli.metrics.history import MetricHistory
from sgl_cli.metrics.snapshot import GpuSnapshot, LoadSnapshot, PrometheusSample
from sgl_cli.ui.dashboard.pane import RenderContext
from sgl_cli.ui.dashboard.panes.alerts import (
    KV_BAD,
    KV_WARN,
    QUEUE_SUSTAIN,
    TEMP_BAD,
    Alert,
    collect,
    render_alerts,
)

# 占位用的“服务在跑”哨兵：本窗口只看 ``handle is None`` 与否，不碰它的内容。
# 写成模块级常量而不是默认值 ``object()``，避开可变/调用式默认参数。
RUNNING: Any = object()


def ctx_of(
    *,
    loads: Any = None,
    prom: Any = None,
    gpu: Any = None,
    handle: Any = RUNNING,  # 非 None 即“在跑”；具体类型本窗口不关心
    history: MetricHistory | None = None,
    height: int = 24,
    width: int = 60,
) -> RenderContext:
    """构造只含本窗口所需数据的帧。默认全空，测试自己摆要的那几项。"""
    return RenderContext(
        frame=1,
        now=time.time(),
        width=width,
        height=height,
        handle=handle,
        frame_data={"loads": loads, "prometheus": prom, "gpu": gpu},
        history=history if history is not None else MetricHistory(),
    )


def history_of(**series: list[float]) -> MetricHistory:
    """按 ``queue=[0,0,1,1,1]`` 这样的形态铺历史，用来测"持续"语义。"""
    history = MetricHistory(history_length=50)
    base = time.time() - 10
    for name, values in series.items():
        for offset, value in enumerate(values):
            history.push(name, value, stamp=base + offset)
    return history


def loads_of(**kwargs: Any) -> LoadSnapshot:
    return LoadSnapshot(**kwargs)


def prom_of(**kwargs: Any) -> PrometheusSample:
    return PrometheusSample(**kwargs)


def severities(alerts: list[Alert]) -> list[str]:
    return [a.severity for a in alerts]


# ---------------------------------------------------------------- 采集面


def test_stopped_server_is_the_only_alert():
    ctx = ctx_of(handle=None, loads=loads_of(num_running_reqs=3))
    alerts = collect(ctx)
    assert [a.severity for a in alerts] == ["bad"]
    assert t("alert.server_stopped") in alerts[0].text


def test_loads_failure_outranks_everything():
    ctx = ctx_of(loads=loads_of(error="connection refused"))
    first = collect(ctx)[0]
    assert first.severity == "bad"
    assert "connection refused" in first.text


def test_metrics_off_is_info_not_error():
    """/metrics 没开是常态：说"看不到什么"，不要渲染成红色故障。"""
    ctx = ctx_of(loads=loads_of(num_running_reqs=0), prom=PrometheusSample(error="404"))
    alerts = collect(ctx)
    assert t("alert.metrics_off") in [a.text for a in alerts]
    assert "info" in severities(alerts)
    assert "bad" not in severities(alerts)


def test_empty_prometheus_counts_as_metrics_off():
    ctx = ctx_of(loads=loads_of(), prom=PrometheusSample())
    assert t("alert.metrics_off") in [a.text for a in collect(ctx)]


# ---------------------------------------------------------------- 排队


def test_sustained_queue_raises_alert():
    history = history_of(queue=[1, 1, 1, 1, 1, 2])
    ctx = ctx_of(loads=loads_of(num_queue_reqs=2, num_running_reqs=4), history=history)
    alerts = [a for a in collect(ctx) if "queue" in t("alert.queue_backlog", queue="0")]
    assert alerts and alerts[0].severity == "warn"
    assert "2" in alerts[0].text


def test_single_frame_queue_blip_is_silent():
    """只有一帧非零 = 抖动，报了就是每次抖动闪一下红，没法看。"""
    short: list[float] = [0] * (QUEUE_SUSTAIN - 1) + [3]
    history = history_of(queue=short)
    ctx = ctx_of(loads=loads_of(num_queue_reqs=3, num_running_reqs=4), history=history)
    texts = [a.text for a in collect(ctx)]
    assert t("alert.queue_backlog", queue="3") not in texts


def test_deep_queue_is_bad():
    history = history_of(queue=[9] * 8)
    ctx = ctx_of(loads=loads_of(num_queue_reqs=9, num_running_reqs=4), history=history)
    queue_alerts = [a for a in collect(ctx) if "9" in a.text]
    assert queue_alerts and queue_alerts[0].severity == "bad"


# ---------------------------------------------------------------- KV Cache


@pytest.mark.parametrize(
    ("usage", "expected"),
    [(KV_BAD, "bad"), (KV_WARN, "warn"), (0.2, None)],
)
def test_kv_thresholds(usage, expected):
    history = history_of(token_usage=[usage] * 6)
    ctx = ctx_of(loads=loads_of(token_usage=usage, num_running_reqs=2), history=history)
    alerts = [a for a in collect(ctx) if "KV" in a.text or "kv" in a.text]
    if expected is None:
        assert alerts == []
    else:
        assert alerts and alerts[0].severity == expected


def test_kv_accepts_percent_scale():
    """服务端有时给 0-1 比例、有时给百分数：85 要当成 85% 而不是 8500%。"""
    history = history_of(token_usage=[85.0] * 5)
    ctx = ctx_of(loads=loads_of(token_usage=85.0), history=history)
    assert any(a.severity == "bad" and "85" in a.text for a in collect(ctx))


# ---------------------------------------------------------------- 其它规则


def test_retracted_counter_reports_cumulative_with_honest_wording():
    prom = prom_of(counters={"sglang:num_retracted_requests_total": 7})
    ctx = ctx_of(loads=loads_of(), prom=prom)
    alert = [a for a in collect(ctx) if "7" in a.text]
    assert alert and alert[0].severity == "warn"
    # 措辞必须讲清是累计值，否则用户以为是这一秒在抢
    assert t("alert.retracted", count="7") == alert[0].text


def test_low_cache_hit_only_Reports_when_busy():
    prom = prom_of(gauges={"sglang:cache_hit_rate": 0.05})
    idle = collect(ctx_of(loads=loads_of(num_running_reqs=0), prom=prom))
    busy = collect(ctx_of(loads=loads_of(num_running_reqs=5), prom=prom))
    assert not any("5%" in a.text for a in idle), "空载时 0% 命中是噪声"
    assert any("5%" in a.text for a in busy)


@pytest.mark.parametrize(("temp", "expected"), [(61.0, None), (88.0, "warn"), (97.0, "bad")])
def test_gpu_temperature_tiers(temp, expected):
    gpu = GpuSnapshot(
        available=True,
        backend="pynvml",
        devices=[{"index": 0, "name": "X", "memory_used": 1.0, "temperature": temp}],
    )
    alerts = [a for a in collect(ctx_of(loads=loads_of(), gpu=gpu)) if "°C" in a.text]
    if expected is None:
        assert alerts == []
    else:
        assert alerts and alerts[0].severity == expected


def test_gpu_unavailable_is_info():
    gpu = GpuSnapshot(available=False, backend="none", error="no pynvml")
    alerts = collect(ctx_of(loads=loads_of(), gpu=gpu))
    assert t("alert.gpu_missing") in [a.text for a in alerts]
    assert "bad" not in severities(alerts)


# ---------------------------------------------------------------- 稳健性


@pytest.mark.parametrize("junk", ["nan", "", "[N/A]", "abc", {}, []])
def test_junk_from_server_never_raises(junk):
    """字段来自服务端，旧版 sglang 会写 "nan"/"[N/A]"；读不懂就当没有。"""
    ctx = ctx_of(loads=loads_of(num_queue_reqs=junk, token_usage=junk, cache_hit_rate=junk))
    collect(ctx)  # 不抛即通过


def test_all_ok_when_healthy():
    history = history_of(queue=[0] * 8, token_usage=[0.2] * 8)
    ctx = ctx_of(
        loads=loads_of(num_running_reqs=4, num_queue_reqs=0, token_usage=0.2), history=history
    )
    alerts = collect(ctx)
    assert [a.severity for a in alerts if a.severity != "info"] == ["ok"]
    assert t("alert.none", running="4") in [a.text for a in alerts]


def test_every_alert_text_is_translated():
    """任何一条规则露出 i18n key 都算失败 —— 界面会直接显示 "alert.xxx"。"""
    history = history_of(queue=[9] * 8, token_usage=[KV_BAD] * 8)
    prom = prom_of(
        counters={"sglang:num_retracted_requests_total": 3},
        gauges={"sglang:cache_hit_rate": 0.01},
    )
    gpu = GpuSnapshot(
        available=True,
        backend="pynvml",
        devices=[{"index": 0, "name": "X", "memory_used": 1.0, "temperature": TEMP_BAD}],
    )
    ctx = ctx_of(
        loads=loads_of(
            num_running_reqs=9, num_queue_reqs=9, token_usage=KV_BAD, cache_hit_rate=0.01
        ),
        prom=prom,
        gpu=gpu,
        history=history,
    )
    alerts = collect(ctx)
    assert len(alerts) >= 4, "这条路径应当一次触发多条规则"
    for alert in alerts:
        assert not alert.text.startswith("alert."), f"缺文案：{alert.text}"


# ---------------------------------------------------------------- 渲染


def test_render_truncates_and_says_so():
    history = history_of(queue=[9] * 8, token_usage=[KV_BAD] * 8)
    gpu = GpuSnapshot(
        available=True,
        backend="pynvml",
        devices=[
            {"index": i, "name": f"G{i}", "memory_used": 1.0, "temperature": 97.0} for i in range(5)
        ],
    )
    ctx = ctx_of(
        loads=loads_of(num_running_reqs=9, num_queue_reqs=9, token_usage=KV_BAD),
        gpu=gpu,
        history=history,
        height=4,
    )
    # 契约（test_dashboard_panes 钉的）：返回单个 Group，标题/正文是它的两条子项
    header, body = render_alerts(ctx).renderables
    plain = body.plain
    assert "alert.more" not in plain  # 已翻译
    assert t("pane.alerts") in header.plain
    assert "另有" in plain or "more" in plain.lower()


def test_render_orders_worst_first():
    history = history_of(queue=[9] * 8, token_usage=[KV_BAD] * 8)
    ctx = ctx_of(
        loads=loads_of(num_running_reqs=9, num_queue_reqs=9, token_usage=KV_BAD), history=history
    )
    _, body = render_alerts(ctx).renderables
    lines = [line for line in body.plain.splitlines() if line.strip()]
    assert lines[0].lstrip().startswith("✗"), f"最严重的该排最前：{lines}"
