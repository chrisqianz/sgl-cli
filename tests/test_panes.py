"""八个 pane 的渲染：有数据时出内容，没数据时出诚实占位而不是崩。

约定：断言只盯**标签与关键数字**，不盯配色与空格，避免把界面微调变成测试维护负担。
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from sgl_cli.i18n import t
from sgl_cli.metrics.snapshot import EngineLogEvent
from sgl_cli.ui.dashboard.pane import RenderContext

PANE_IDS = [
    "session",
    "concurrency",
    "scheduler",
    "throughput",
    "latency",
    "kv_cache",
    "gpu",
    "logs",
]


def render_text(renderable: Any, width: int = 70) -> str:
    """把 rich 可渲染物打成纯文本（无色、无终端控制符）。"""
    from rich.console import Console

    console = Console(width=width, force_terminal=False, color_system=None)
    with console.capture() as capture:
        console.print(renderable, end="")
    return capture.get()


def render_pane(registry, pane_id: str, ctx: RenderContext, width: int = 70) -> str:  # noqa: ANN001
    return render_text(registry.must_get(pane_id).render(ctx), width=width)


# ---------------------------------------------------------------- 冒烟与健壮性


@pytest.mark.parametrize("pane_id", PANE_IDS)
def test_pane_renders_content(registry, make_ctx, pane_id):
    text = render_pane(registry, pane_id, make_ctx(width=70, height=16))
    assert text.strip(), f"{pane_id} 渲染为空"


@pytest.mark.parametrize("pane_id", PANE_IDS)
def test_pane_survives_no_data(registry, make_ctx, pane_id):
    """全空帧 + 无 handle：``--no-metrics``、服务刚启动、/metrics 关闭时的常态。"""
    ctx = make_ctx(width=60, height=12, frame={}, handle_obj=None)
    text = render_pane(registry, pane_id, ctx)
    assert text.strip(), f"{pane_id} 在无数据时应当给出占位文案"


@pytest.mark.parametrize("pane_id", PANE_IDS)
def test_pane_survives_partial_data(registry, make_ctx, loads, pane_id):
    """只有 loads 一个 section 时也不能炸（最常见的一半数据场景）。"""
    ctx = make_ctx(width=56, height=12, frame={"loads": loads})
    assert render_pane(registry, pane_id, ctx).strip()


def test_pane_focus_does_not_change_content(registry, make_ctx):
    """焦点只影响边框（由 app 负责），pane 内容应保持一致。"""
    for pane_id in PANE_IDS:
        plain = render_pane(registry, pane_id, make_ctx(height=14, focused=False))
        hot = render_pane(registry, pane_id, make_ctx(height=14, focused=True))
        assert plain == hot, f"{pane_id} 的内容不该随焦点变化"


# ---------------------------------------------------------------- 会话窗口


def test_session_pane_lists_sessions(registry, make_ctx):
    # 行高决定能画几行，给够高度才能看到夹具里的全 5 条
    text = render_pane(registry, "session", make_ctx(height=30))
    assert "req-0001" in text
    assert "req-0005" in text


def test_session_pane_limits_rows_to_available_height(registry, make_ctx):
    """窗口只有一行高时不能把表格拉出屏幕，取最前面几条。"""
    text = render_pane(registry, "session", make_ctx(height=16))
    assert "req-0001" in text
    assert text.count("req-") <= 4


def test_session_pane_marks_inferred_source(registry, make_ctx, session_rows):
    """推断出来的会话必须标明来源，不能冒充服务端权威数据。"""
    rows = [
        type(session_rows[0])(
            sid="req-infer",
            state="active",
            started_at=session_rows[0].started_at,
            last_seen=session_rows[0].last_seen,
            phase="decode",
            tokens_est=99,
            source="inferred",
        )
    ]
    ctx = make_ctx(height=12, frame={"sessions": rows})
    text = render_pane(registry, "session", ctx)
    assert "req-infer" in text
    assert "推断" in text or "~" in text or "inferred" in text


def test_session_pane_without_handle_uses_frame_rows(registry, make_ctx, session_rows):
    """handle 停掉之后仍要能从最后一帧里读到会话。"""
    ctx = make_ctx(height=12, frame={"sessions": session_rows}, handle_obj=None)
    assert "req-0001" in render_pane(registry, "session", ctx)


# ---------------------------------------------------------------- 并发窗口


def test_concurrency_pane_shows_running_and_queue(registry, make_ctx):
    text = render_pane(registry, "concurrency", make_ctx(height=16))
    assert "7" in text  # num_running_reqs
    assert "2" in text  # num_queue_reqs


def test_concurrency_pane_shows_request_capacity(registry, make_ctx, loads):
    """并发窗口要给出服务端允许的最大并发，用户才知道 7/64 是不是快满了。"""
    text = render_pane(registry, "concurrency", make_ctx(height=16, frame={"loads": loads}))
    assert "Max concurrent" in text
    assert "64" in text


def test_concurrency_pane_flags_queue_pressure(registry, make_ctx, loads):
    """排队压力高是个信号，不该和普通状态长一个样。"""
    busy = type(loads)(
        num_running_reqs=64,
        num_queue_reqs=40,
        num_waiting_reqs=30,
        token_usage=0.97,
        max_total_tokens=120_000,
        source="http",
    )
    calm = render_pane(registry, "concurrency", make_ctx(height=16, frame={"loads": loads}))
    hot = render_pane(registry, "concurrency", make_ctx(height=16, frame={"loads": busy}))
    assert hot != calm


# ---------------------------------------------------------------- 调度窗口


def test_scheduler_pane_shows_waiting_and_prefill_split(registry, make_ctx):
    text = render_pane(registry, "scheduler", make_ctx(height=16))
    assert "1" in text
    assert "2" in text


def test_scheduler_pane_idle_when_empty(registry, make_ctx, loads):
    idle = type(loads)(num_running_reqs=0, num_queue_reqs=0, num_waiting_reqs=0, source="http")
    text = render_pane(registry, "scheduler", make_ctx(height=12, frame={"loads": idle}))
    assert text.strip()


# ---------------------------------------------------------------- 吞吐 / 延迟


def test_throughput_pane_uses_metrics(registry, make_ctx):
    text = render_pane(registry, "throughput", make_ctx(height=16))
    assert "t/s" in text


def test_throughput_pane_without_prometheus_still_renders(registry, make_ctx, loads):
    """/metrics 关掉时靠日志推断，得说明来源而不是假装精确。"""
    text = render_pane(registry, "throughput", make_ctx(height=16, frame={"loads": loads}))
    assert text.strip()


def test_latency_pane_shows_percentiles(registry, make_ctx):
    text = render_pane(registry, "latency", make_ctx(height=16))
    assert "TTFT" in text or "E2E" in text


def test_latency_pane_without_prometheus_is_honest(registry, make_ctx, loads):
    """没有 /metrics 就不该编出百分位。"""
    text = render_pane(registry, "latency", make_ctx(height=16, frame={"loads": loads}))
    assert "p99" not in text or "—" in text


# ---------------------------------------------------------------- KV / GPU


def test_kv_cache_pane_shows_usage(registry, make_ctx):
    text = render_pane(registry, "kv_cache", make_ctx(height=16))
    assert "62" in text


def test_kv_cache_pane_shows_cache_hit_rate(registry, make_ctx):
    text = render_pane(registry, "kv_cache", make_ctx(height=16))
    assert "31" in text  # sglang:cache_hit_rate 0.31


def test_gpu_pane_lists_devices(registry, make_ctx):
    text = render_pane(registry, "gpu", make_ctx(height=16))
    assert "A100" in text
    assert "nvidia-smi" in text


def test_gpu_pane_without_devices(registry, make_ctx, gpu):
    none = type(gpu)(available=False, backend="psutil", devices=[], error="no nvidia-smi")
    text = render_pane(registry, "gpu", make_ctx(height=12, frame={"gpu": none}))
    assert text.strip()


# ---------------------------------------------------------------- 日志窗口


def test_logs_pane_shows_entries(registry, make_ctx):
    text = render_pane(registry, "logs", make_ctx(height=12))
    assert "running-req" in text or "decode batch" in text


def test_logs_pane_keeps_one_line_per_entry(registry, make_ctx):
    """一条日志炸成三行会立刻把八窗口布局弄散架。"""
    width = 40
    text = render_pane(registry, "logs", make_ctx(height=10), width=width)
    body = [ln for ln in text.splitlines() if ln.strip()]
    for line in body:
        assert len(line) <= width + 8, f"日志行超宽可能被换行：{line!r}"


def test_logs_pane_honours_filter(registry, make_ctx):
    plain = render_pane(registry, "logs", make_ctx(height=10))
    filtered = render_pane(registry, "logs", make_ctx(height=10, prefs={"_filter": "ERROR"}))
    assert filtered != plain
    assert "ERROR" in filtered


def test_logs_pane_honours_scroll(registry, make_ctx):
    top = render_pane(registry, "logs", make_ctx(height=8))
    scrolled = render_pane(registry, "logs", make_ctx(height=8, prefs={"_scroll": 3}))
    assert top != scrolled


def test_logs_pane_marks_frozen_state(registry, make_ctx, handle):
    handle.logs.freeze()
    live = render_pane(registry, "logs", make_ctx(height=10))
    assert "Live" not in live or "[Live]" not in live


# ---------------------------------------------------------------- 调度窗口（事件驱动部分）


def _batch(phase: str, seq: int, tokens: int = 256) -> EngineLogEvent:
    return EngineLogEvent(
        timestamp=time.time(),
        kind="batch",
        phase=phase,
        fields={"new_seq_tokens": float(tokens)},
    )


def test_scheduler_pane_counts_prefill_and_decode(registry, make_ctx):
    """批次节律：prefill/decode 得各自数到，里程碑不能混进来。"""
    events = (
        [_batch("prefill", i) for i in range(3)]
        + [_batch("decode", i) for i in range(2)]
        + [EngineLogEvent(timestamp=time.time(), kind="milestone", name="weights_loaded")]
    )
    text = render_pane(registry, "scheduler", make_ctx(height=16, frame={"events": events}))
    assert "prefill 3" in text
    assert "decode 2" in text
    assert "weights_loaded" not in text  # 里程碑不是批次，进了柱图会把节律稀释


def test_scheduler_pane_bucket_labels_are_unique(registry, make_ctx, loads, prom):
    """同一个指标从两个源各来一份时，不能把同一行画两遍。

    ``queues.retracted``（/v1/loads）与 ``num_retracted_requests_total``（/metrics）
    是两个键、同一个标签，只按键名去重拦不住。
    """
    from sgl_cli.ui.dashboard.panes.load import _scheduler_extras

    loaded = type(loads)(
        num_running_reqs=4,
        num_used_tokens=1000,
        max_total_tokens=4096,
        source="http",
        queues={"waiting": 2, "retracted": 1},
    )
    extras = _scheduler_extras(loaded, prom)
    labels = [t(f"field.{key}") for key, _ in extras]
    assert labels, "分桶不该全空，否则这个用例测不到东西"
    assert len(labels) == len(set(labels)), f"标签重复：{labels}"
    assert sum(1 for label in labels if label == "Retracted") == 1
