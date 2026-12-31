"""看板测试共用夹具。

这些假对象刻意**不 import scripts/smoke_dashboard**：冒烟脚本是给人跑的一次性工具，
测试不能依赖它，否则改脚本会把测试连带弄坏。
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from sgl_cli.metrics.history import MetricHistory
from sgl_cli.metrics.session import SessionRow
from sgl_cli.metrics.snapshot import (
    EngineLogEvent,
    GpuSnapshot,
    LoadSnapshot,
    PrometheusSample,
)
from sgl_cli.server.logs import LogBuffer, parse_line
from sgl_cli.ui.dashboard.pane import RenderContext
from sgl_cli.ui.dashboard.panes import build_default_panes
from sgl_cli.ui.dashboard.registry import get_registry, reset_registry

SERIES_NAMES = (
    "running",
    "queue",
    "waiting",
    "token_usage",
    "gen_tps",
    "prompt_tps",
    "req_tps",
    "ttft_ms",
    "e2e_ms",
    "queue_ms",
    "gpu_util",
    "gpu_mem_used",
    "sessions",
)


@pytest.fixture
def registry():
    """每个测试一个干净的注册表（注册表是模块级单例，必须重置）。"""
    reset_registry()
    reg = get_registry()
    for spec in build_default_panes():
        reg.register(spec, replace=True)
    yield reg
    reset_registry()


@pytest.fixture
def use_language():
    """临时切界面语言（i18n 是进程级单例，测完必须还原）。"""
    from sgl_cli.i18n.manager import I18nManager, get_i18n, set_i18n

    saved = get_i18n()

    def _use(lang: str) -> str:
        set_i18n(I18nManager(lang))
        return lang

    yield _use
    set_i18n(saved)


@pytest.fixture
def loads() -> LoadSnapshot:
    return LoadSnapshot(
        timestamp=time.time(),
        num_running_reqs=7,
        num_queue_reqs=2,
        num_waiting_reqs=1,
        num_unreceived_reqs=3,
        num_grammar_queue_reqs=1,
        gen_throughput=42.5,
        cache_hit_rate=0.37,
        scheduler_utilization=0.81,
        num_used_tokens=48_000,
        queues={"waiting": 2, "grammar": 1, "retracted": 1},
        token_usage=0.62,
        max_total_tokens=120_000,
        max_running_requests=64,
        source="http",
        degraded=False,
    )


@pytest.fixture
def prom() -> PrometheusSample:
    return PrometheusSample(
        counters={
            "sglang:prompt_tokens_total": 1000.0,
            "sglang:generation_tokens_total": 500.0,
            "sglang:num_retracted_requests_total": 2.0,
        },
        gauges={
            "sglang:cache_hit_rate": 0.31,
            "sglang:token_usage": 0.62,
            "sglang:num_used_tokens": 48_000.0,
        },
        prompt_throughput=520.0,
        generation_throughput=1180.0,
        request_throughput=6.4,
        prompt_latency_avg=0.14,
        e2e_latency_avg=1.9,
        queue_latency_avg=0.008,
        histogram_counts={
            "sglang:time_to_first_token_seconds": {0.1: 5.0, 0.2: 40.0, 1.0: 60.0},
        },
    )


@pytest.fixture
def gpu() -> GpuSnapshot:
    return GpuSnapshot(
        available=True,
        backend="nvidia-smi",
        devices=[
            {
                "index": 0,
                "name": "NVIDIA A100-SXM4-80GB",
                "memory_used": 40_000.0,
                "memory_total": 81_920.0,
                "utilization": 78.0,
            },
            {
                "index": 1,
                "name": "NVIDIA A100-SXM4-80GB",
                "memory_used": 39_000.0,
                "memory_total": 81_920.0,
                "utilization": 82.0,
            },
        ],
        memory_used=79_000.0,
        memory_total=163_840.0,
    )


@pytest.fixture
def events() -> list[EngineLogEvent]:
    now = time.time()
    return [
        EngineLogEvent(
            timestamp=now - i,
            kind="batch",
            phase="decode" if i % 3 else "prefill",
            fields={"new_seq_tokens": 8 + i, "running_req": 7},
        )
        for i in range(12)
    ]


@pytest.fixture
def session_rows() -> list[SessionRow]:
    now = time.time()
    return [
        SessionRow(
            sid=f"req-{i:04d}",
            state="active" if i % 2 else "draining",
            started_at=now - 30 * i,
            last_seen=now - i,
            phase="decode",
            tokens_est=120 * i,
            source="inferred",
        )
        for i in range(1, 6)
    ]


class FakeSessions:
    """SessionTracker 的最小替身（pane 只用到 rows()）。"""

    def __init__(self, rows: list[SessionRow]) -> None:
        self._rows = rows

    def rows(self, limit: int | None = None, *, include_idle: bool = False) -> list[SessionRow]:
        return self._rows if limit is None else self._rows[:limit]

    def summary(self) -> dict[str, Any]:
        return {"active": sum(1 for r in self._rows if r.state == "active")}


class FakeHandle:
    """给 collector / pane 用的假 ServerHandle。

    ``poll`` 可被测试替换成抛异常的版本，用来验证采集线程不崩。
    """

    model_path = "/models/Qwen2.5-7B-Instruct"
    running = True
    uptime = 3600.0
    base_url = "http://127.0.0.1:30000"

    def __init__(self, frame: dict[str, Any] | None = None) -> None:
        self.logs = LogBuffer(maxlen=200)
        for i in range(40):
            self.logs.append(
                parse_line(
                    f"[2026-12-10 08:00:{i:02d}] INFO  scheduler: decode batch, "
                    f"#running-req: 4, gen throughput (token/s): {900 + i}"
                )
            )
        self.logs.append(parse_line("ERROR something exploded in the scheduler"))
        self._frame = frame or {}
        self.polls = 0
        self.fail_with: Exception | None = None

    @property
    def sessions(self) -> FakeSessions:  # type: ignore[no-redef]
        return FakeSessions(list(self._frame.get("sessions") or []))

    def status(self) -> str:
        return "running"

    def poll(self) -> dict[str, Any]:
        self.polls += 1
        if self.fail_with is not None:
            raise self.fail_with
        return self._frame


@pytest.fixture
def frame(loads, prom, gpu, events, session_rows) -> dict[str, Any]:
    return {
        "loads": loads,
        "prometheus": prom,
        "gpu": gpu,
        "events": events,
        "sessions": session_rows,
    }


@pytest.fixture
def handle(frame) -> FakeHandle:
    return FakeHandle(frame)


@pytest.fixture
def history() -> MetricHistory:
    hist = MetricHistory(history_length=60)
    now = time.time()
    for i in range(40):
        stamp = now - (40 - i)
        hist.push("running", 3 + (i % 5), stamp=stamp)
        hist.push("queue", 1 if i % 7 == 0 else 0, stamp=stamp)
        hist.push("waiting", 0, stamp=stamp)
        hist.push("token_usage", 0.4 + 0.01 * (i % 20), stamp=stamp)
        hist.push("gen_tps", 850 + i * 3, stamp=stamp)
        hist.push("prompt_tps", 500 + i, stamp=stamp)
        hist.push("req_tps", 4.0 + i / 50, stamp=stamp)
        hist.push("ttft_ms", 120 + i, stamp=stamp)
        hist.push("e2e_ms", 1400 + i * 5, stamp=stamp)
        hist.push("queue_ms", 5 + i / 10, stamp=stamp)
        hist.push("gpu_util", 60 + (i % 30), stamp=stamp)
        hist.push("gpu_mem_used", 30.0 + i / 40, stamp=stamp)
        hist.push("sessions", 3, stamp=stamp)
    return hist


@pytest.fixture
def make_ctx(handle, history, frame):
    """RenderContext 工厂：测试只关心自己需要的维度，其余给合理默认。

    默认注入完整的 ``frame`` 夹具（loads/prometheus/gpu/events/sessions 全有），
    要测缺数据场景就显式传 ``frame={}`` 或只传某个 section。
    """

    def _make(
        *,
        width: int = 48,
        height: int = 24,
        focused: bool = False,
        frame: dict[str, Any] | None = None,
        prefs: dict[str, Any] | None = None,
        paused: bool = False,
        handle_obj: Any = None,
    ) -> RenderContext:
        return RenderContext(
            frame=7,
            now=time.time(),
            width=width,
            height=height,
            focused=focused,
            handle=handle_obj if handle_obj is not None else handle,
            frame_data=dict(frame) if frame is not None else dict(frame_data_default),
            history=history,
            config=None,
            prefs=prefs or {},
            paused=paused,
        )

    frame_data_default = frame or {}
    return _make
