#!/usr/bin/env python
"""整屏文本快照：没有终端也能检查看板排面。

用法::

    PYTHONPATH=src .venv/bin/python scripts/snapshot_dashboard.py
    PYTHONPATH=src .venv/bin/python scripts/snapshot_dashboard.py --width 100 --height 34
    PYTHONPATH=src .venv/bin/python scripts/snapshot_dashboard.py --empty   # 服务停止态

数据是造的代表性一帧（运行中 / 3 请求并发 / KV 62% / 单卡 5090），不连服务、
不碰真机。字段全部走真实 dataclass，跟 pane 的契约保持一致 —— 布局/对齐的
回归想「看一眼」时，别再靠截图（模型读不了图，真机还得跑过去看）。
"""

from __future__ import annotations

import argparse
import io
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from rich.console import Console

from sgl_cli.config.manager import ConfigManager
from sgl_cli.metrics.history import MetricHistory
from sgl_cli.metrics.snapshot import EngineLogEvent, GpuSnapshot, LoadSnapshot, PrometheusSample
from sgl_cli.metrics.sources import E2E_LATENCY, PROMPT_LATENCY, QUEUE_LATENCY
from sgl_cli.ui.dashboard.app import DashboardApp
from sgl_cli.ui.dashboard.registry import get_registry


class _Entry:
    """日志行：logs pane 只认 ``stamp()`` / ``level`` / ``text()``。"""

    def __init__(self, level: str, text: str, ago: float, now: float) -> None:
        self.level = level
        self._text = text
        self._stamp = time.strftime("%H:%M:%S", time.localtime(now - ago))
        self.is_event = False

    def stamp(self) -> str:
        return self._stamp

    def text(self) -> str:
        return self._text


class _LogBuffer:
    """日志缓冲最小实现：``filter`` + ``len`` + ``paused``。"""

    paused = False

    def __init__(self, entries: list[_Entry]) -> None:
        self._entries = entries

    def filter(self, needle: str | None = None, limit: int = 50) -> list[_Entry]:
        rows = (
            self._entries
            if not needle
            else [e for e in self._entries if needle.lower() in e.text().lower()]
        )
        return rows[-limit:]

    def __len__(self) -> int:
        return len(self._entries)


class _StubCollector:
    """替身采集器：``snapshot()`` / ``history`` / 两个布尔。"""

    def __init__(self, frame: dict[str, Any], history: MetricHistory) -> None:
        self._frame = frame
        self.history = history
        self.paused = False
        self.server_gone = False

    def snapshot(self) -> dict[str, Any]:
        return dict(self._frame)

    @property
    def stats(self) -> dict[str, Any]:
        return {"frame": 40, "last_poll": time.time() - 0.4, "errors": 0}


def _history(now: float) -> MetricHistory:
    """40 个点的趋势：gen_tps 在 380~450 抖动、KV 爬坡、排队偶发。"""
    history = MetricHistory(history_length=120)
    for i in range(40):
        stamp = now - (40 - i)
        wave = (i % 9) - 4
        history.push("gen_tps", 410 + wave * 7, stamp=stamp)
        history.push("token_usage", 0.54 + i * 0.002, stamp=stamp)
        history.push("queue", 1 if i % 11 == 0 else 0, stamp=stamp)
        history.push("gpu_util", 84 + wave, stamp=stamp)
        history.push("prompt_throughput", 1100 + wave * 40, stamp=stamp)
    return history


def _frame(now: float) -> tuple[dict[str, Any], Any]:
    loads = LoadSnapshot(
        timestamp=now,
        num_running_reqs=3,
        num_queue_reqs=1,
        num_waiting_reqs=2,
        num_unreceived_reqs=0,
        max_running_requests=16,
        gen_throughput=412.0,
        cache_hit_rate=0.37,
        scheduler_utilization=0.71,
        num_used_tokens=183_000,
        max_total_tokens=295_000,
        token_usage=0.62,
        queues={"waiting": 2, "grammar": 0, "paused": 0, "retracted": 0, "prealloc_ready": 1},
        memory={"weight_gb": 56.0, "kv_cache_gb": 89.5, "available_gb": 12.3},
        source="/v1/loads",
    )
    prom = PrometheusSample(
        timestamp=now,
        counters={
            "sglang:prompt_tokens_total": 1_204_000,
            "sglang:generation_tokens_total": 812_000,
            "sglang:num_requests_total": 9_212,
        },
        gauges={
            "sglang:num_running_reqs": 3,
            "sglang:num_queue_reqs": 1,
            "sglang:token_usage": 0.62,
        },
        prompt_latency_avg=0.185,
        e2e_latency_avg=4.312,
        queue_latency_avg=0.008,
        prompt_throughput=1183.0,
        generation_throughput=412.0,
        request_throughput=6.4,
        histogram_counts={
            PROMPT_LATENCY: {0.05: 120, 0.1: 480, 0.2: 900, 0.5: 1100, 1.0: 1180},
            E2E_LATENCY: {1.0: 90, 2.0: 420, 4.0: 880, 8.0: 1120, 16.0: 1180},
            QUEUE_LATENCY: {0.001: 300, 0.005: 900, 0.01: 1120, 0.05: 1180},
        },
    )
    gpu = GpuSnapshot(
        timestamp=now,
        available=True,
        backend="pynvml",
        devices=[
            {
                "index": 0,
                "name": "NVIDIA GeForce RTX 5090 D",
                "utilization": 87.0,
                "memory_used": 30_600,  # MiB
                "memory_total": 33_400,
                "temperature": 71.0,
                "power_w": 402.0,
            }
        ],
        memory_used=29.9,
        memory_total=32.6,
    )
    events = [
        EngineLogEvent(
            timestamp=now - 0.4 * i,
            kind="batch",
            phase="prefill" if i % 5 == 0 else "decode",
            fields={"new_seq_tokens": 2800 + (i % 7) * 120},
        )
        for i in range(12)
    ]
    sessions = [
        SimpleNamespace(
            sid="a1b2c3d4e5f6",
            state="active",
            phase="decode",
            started_at=now - 3600,
            tokens_est=82_400,
            source="inferred",
        ),
        SimpleNamespace(
            sid="0f9e8d7c6b5a",
            state="draining",
            phase="prefill",
            started_at=now - 180,
            tokens_est=9_100,
            source="inferred",
        ),
        SimpleNamespace(
            sid="778899aabbcc",
            state="idle",
            phase="—",
            started_at=now - 7200,
            tokens_est=51_700,
            source="server",
        ),
    ]
    frame = {
        "loads": loads,
        "prometheus": prom,
        "gpu": gpu,
        "events": events,
        "sessions": sessions,
    }
    handle = SimpleNamespace(
        model_path="/home/models/Qwen4-35B-A3B-FP8",
        base_url="http://127.0.0.1:30000",
        status=lambda: "healthy",
        sessions=None,
        logs=_LogBuffer(
            [
                _Entry("info", "server ready, listening on 0.0.0.0:30000", 61, now),
                _Entry("info", "capture cuda graph begin, bs=[1,2,4,8,16]", 58, now),
                _Entry("info", "capture cuda graph end, elapsed=4.2s", 54, now),
                _Entry("warning", "retract request: kv cache full (retracted=1)", 40, now),
                _Entry("info", "prefill batch size=12, new_seq_tokens=3412", 22, now),
                _Entry("info", "decode batch size=3, gen_tokens=128", 9, now),
                _Entry("error", "session aborted: client disconnected", 3, now),
            ]
        ),
    )
    return frame, handle


def _empty_frame(now: float) -> tuple[dict[str, Any], Any]:
    """服务停止态：除 GPU（本地采样）外全空。"""
    gpu = GpuSnapshot(
        timestamp=now,
        available=True,
        backend="pynvml",
        devices=[
            {
                "index": 0,
                "name": "NVIDIA GeForce RTX 5090 D",
                "utilization": 0.0,
                "memory_used": 1_200,
                "memory_total": 33_400,
                "temperature": 44.0,
                "power_w": 38.0,
            }
        ],
        memory_used=1.2,
        memory_total=32.6,
    )
    frame = {
        "loads": None,
        "prometheus": None,
        "gpu": gpu,
        "events": [],
        "sessions": [],
    }
    handle = SimpleNamespace(
        model_path="/home/models/Qwen4-35B-A3B-FP8",
        base_url="http://127.0.0.1:30000",
        status=lambda: "stopped",
        sessions=None,
        logs=_LogBuffer([]),
    )
    return frame, handle


def main() -> int:
    parser = argparse.ArgumentParser(description="看板整屏文本快照")
    parser.add_argument("--width", type=int, default=120)
    parser.add_argument("--height", type=int, default=44)
    parser.add_argument("--empty", action="store_true", help="服务停止态")
    parser.add_argument("--no-title", action="store_true", help="不打印分隔题头")
    args = parser.parse_args()

    now = time.time()
    if args.empty:
        frame, handle = _empty_frame(now)
        history = MetricHistory(history_length=120)
    else:
        frame, handle = _frame(now)
        history = _history(now)

    config = ConfigManager(config_dir=Path(tempfile.mkdtemp(prefix="sgl-snap-")))
    app = DashboardApp(handle, config=config, registry=get_registry())
    app.collector = _StubCollector(frame, history)  # type: ignore[assignment]
    app._frame = 40

    layout = app._ensure_layout(args.width)
    app.focus.set_order(layout.order())
    screen = app._dashboard_screen(layout, args.width, args.height)

    sink = io.StringIO()
    console = Console(
        width=args.width,
        height=args.height,
        color_system=None,
        force_terminal=False,
        file=sink,
    )
    console.print(screen)
    rendered = sink.getvalue()

    if not args.no_title:
        print(f"=== {args.width}x{args.height} {'stopped' if args.empty else 'running'} ===")
        ruler = "".join(str(i % 10) for i in range(args.width))
        print(ruler)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
