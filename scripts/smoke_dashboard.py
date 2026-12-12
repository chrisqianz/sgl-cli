"""看板渲染冒烟：用假数据把每个 pane 画一遍，确认没有 pane 会抛异常。"""

from __future__ import annotations

import io
import time
from typing import Any, cast

from rich.console import Console

from sgl_cli.metrics.history import MetricHistory
from sgl_cli.metrics.snapshot import (
    EngineLogEvent,
    GpuSnapshot,
    LoadSnapshot,
    PrometheusSample,
)
from sgl_cli.server.logs import LogBuffer, parse_line
from sgl_cli.ui.dashboard.pane import RenderContext
from sgl_cli.ui.dashboard.registry import get_registry


class FakeSessions:
    def rows(self, limit=None):
        from sgl_cli.metrics.session import SessionRow

        now = time.time()
        return [
            SessionRow(
                sid=f"req-{i:04d}",
                state="active",
                started_at=now - 30 * i,
                phase="decode",
                tokens_est=120 * i,
                source="inferred",
            )
            for i in range(1, 6)
        ]


class FakeHandle:
    model_path = "/models/Qwen2.5-7B-Instruct"
    running = True
    uptime = 3600.0
    base_url = "http://127.0.0.1:30000"

    def __init__(self) -> None:
        self.logs = LogBuffer(maxlen=200)
        for i in range(40):
            self.logs.append(
                parse_line(
                    f"[2026-12-10 08:00:{i:02d}] INFO  {__name__}: decode batch, #running-req: 4, "
                    f"gen throughput (token/s): {900 + i}"
                )
            )
        self.logs.append(parse_line("ERROR something exploded in the scheduler"))
        self.sessions = FakeSessions()

    def status(self) -> str:
        return "running"


def build_history() -> MetricHistory:
    history = MetricHistory(history_length=60)
    for i in range(40):
        stamp = time.time() - (40 - i)
        history.push("running", 3 + (i % 5), stamp=stamp)
        history.push("queue", 1 if i % 7 == 0 else 0, stamp=stamp)
        history.push("waiting", 0, stamp=stamp)
        history.push("token_usage", 0.4 + 0.01 * (i % 20), stamp=stamp)
        history.push("gen_tps", 850 + i * 3, stamp=stamp)
        history.push("prompt_tps", 500 + i, stamp=stamp)
        history.push("req_tps", 4.0 + i / 50, stamp=stamp)
        history.push("ttft_ms", 120 + i, stamp=stamp)
        history.push("e2e_ms", 1400 + i * 5, stamp=stamp)
        history.push("queue_ms", 5 + i / 10, stamp=stamp)
        history.push("gpu_util", 60 + (i % 30), stamp=stamp)
        history.push("gpu_mem_used", 30.0 + i / 40, stamp=stamp)
        history.push("sessions", 5, stamp=stamp)
    return history


def main() -> int:
    registry = get_registry()
    specs = registry.all()
    print(f"registered panes: {len(specs)} -> {sorted(s.id for s in specs)}")
    # 不写死个数：pane 是声明式注册的（ADR-3），加窗口不应该要求改这个脚本。
    # 只卡住“至少要有一批核心窗口”与“不能重复注册”。
    ids = [s.id for s in specs]
    assert len(ids) == len(set(ids)), f"duplicate pane ids: {ids}"
    assert len(ids) >= 8, f"expected at least 8 panes, got {len(ids)}"

    handle = FakeHandle()
    loads = LoadSnapshot(
        num_running_reqs=7,
        num_queue_reqs=2,
        num_waiting_reqs=1,
        num_unreceived_reqs=3,
        num_grammar_queue_reqs=1,
        gen_throughput=42.5,
        cache_hit_rate=0.37,
        scheduler_utilization=0.81,
        num_used_tokens=48000,
        queues={"waiting": 2, "grammar": 1, "retracted": 1},
        token_usage=0.62,
        max_total_tokens=120000,
        max_running_requests=64,
    )
    # 部分较新 SGLang 才有的字段：用 setattr 模拟，验证 pane 的 getattr 默认值路径
    for key, value in {"num_used_tokens": 48000, "retracted": 2}.items():
        setattr(loads, key, value)
    prom = PrometheusSample(
        counters={"sglang:prompt_tokens_total": 1000, "sglang:generation_tokens_total": 500},
        gauges={"sglang:cache_hit_rate": 0.31, "sglang:token_usage": 0.62},
        prompt_throughput=520.0,
        generation_throughput=1180.0,
        request_throughput=6.4,
        prompt_latency_avg=0.14,
        e2e_latency_avg=1.9,
        queue_latency_avg=0.008,
        histogram_counts={
            "sglang:time_to_first_token_seconds": {0.1: 5.0, 0.2: 40.0, 1.0: 60.0},
            "sglang:e2e_request_latency_seconds": {1.0: 10.0, 3.0: 55.0},
            "sglang:queue_time_seconds": {0.01: 50.0, 0.1: 60.0},
        },
    )
    gpu = GpuSnapshot(
        available=True,
        backend="nvidia-smi",
        devices=[
            {
                "index": 0,
                "name": "NVIDIA A100-SXM4-80GB",
                "memory_used": 40000.0,
                "memory_total": 81920.0,
                "utilization": 78.0,
                # 温度/功耗：第一张给正常值验证输出，第二张故意缺失验证「读不到就不写」
                "temperature": 61.0,
                "power_w": 312.0,
            },
            {
                "index": 1,
                "name": "NVIDIA A100-SXM4-80GB",
                "memory_used": 39000.0,
                "memory_total": 81920.0,
                "utilization": 82.0,
                "temperature": None,
                "power_w": None,
            },
        ],
        memory_used=79000.0,
        memory_total=163840.0,
    )
    events = [
        EngineLogEvent(
            timestamp=time.time() - i,
            kind="batch",
            phase="decode",
            fields={"new_seq_tokens": 8 + i},
        )
        for i in range(12)
    ]
    history = build_history()
    stream = io.StringIO()
    buffer = Console(file=stream, width=110, height=30, force_terminal=True)
    failures = 0
    for spec in specs:
        ctx = RenderContext(
            frame=7,
            now=time.time(),
            width=48,
            height=24,
            focused=(spec.id == "logs"),
            handle=cast(Any, handle),
            frame_data={
                "loads": loads,
                "prometheus": prom,
                "gpu": gpu,
                "events": events,
                "sessions": handle.sessions.rows(),
            },
            history=history,
            config=None,
            prefs={"_scroll": 0, "_filter": "", "_focused": "logs"},
            paused=False,
        )
        try:
            renderable = spec.render(ctx)
            buffer.print(renderable)
            text = stream.getvalue()
            stream.seek(0)
            stream.truncate(0)
            print(f"  ok   {spec.id:<12} title={spec.title()!r} chars={len(text)}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            import traceback

            print(f"  FAIL {spec.id}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
    print("FAILURES:", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
