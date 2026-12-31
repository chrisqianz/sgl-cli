"""overview 预设窗口：有数据时画对数字，无数据时不崩、显示 —。"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
from rich.console import Console

from sgl_cli.metrics.history import MetricHistory
from sgl_cli.metrics.snapshot import GpuSnapshot
from sgl_cli.metrics.sources import GpuSource
from sgl_cli.ui.dashboard.app import LAYOUT_PRESETS
from sgl_cli.ui.dashboard.panes import build_default_panes, overview


def _ctx(**frame_data):
    return overview.RenderContext(frame=1, now=1000.0, width=60, height=12, **frame_data)


def _prom(**kw):
    base = dict(
        prompt_throughput=1523.0,
        generation_throughput=98.9,
        prompt_latency_avg=0.82,
        e2e_latency_avg=6.4,
        queue_latency_avg=0.12,
        gauges={"sglang:num_used_tokens": 4316.0, "sglang:token_usage": 0.499},
    )
    base.update(kw)
    return SimpleNamespace(**base)


def _render_text(renderable) -> str:
    console = Console(width=80, force_terminal=False)
    with console.capture() as cap:
        console.print(renderable)
    return cap.get()


def test_decode_card_shows_value_peak_and_sparkline():
    history = MetricHistory()
    for value in (80.0, 98.9, 201.1, 120.0):
        history.push("gen_tps", value)
    ctx = _ctx(frame_data={"prometheus": _prom()}, history=history)
    text = _render_text(overview.render_decode(ctx))
    assert "98.9" in text
    assert "Peak" in text and "201" in text
    # 折线是 braille 点阵（U+2800–U+28FF），不是单行方块档
    assert any("\u2800" <= ch <= "\u28ff" for ch in text)


def test_prefill_card_uses_prompt_throughput():
    history = MetricHistory()
    history.push("prompt_tps", 1523.0)
    history.push("prompt_tps", 900.0)
    ctx = _ctx(frame_data={"prometheus": _prom()}, history=history)
    text = _render_text(overview.render_prefill(ctx))
    assert "1,523" in text


def test_throughput_card_empty_metrics():
    ctx = _ctx(frame_data={"prometheus": SimpleNamespace()})
    text = _render_text(overview.render_decode(ctx))
    assert "—" in text


def test_header_shows_model_gpu_and_kv_tokens():
    gpu = SimpleNamespace(
        backend="pynvml",
        devices=[{"name": "NVIDIA GeForce RTX 5090 D"}],
    )
    loads = SimpleNamespace(max_total_tokens=8633, num_used_tokens=None)
    ctx = _ctx(
        handle=SimpleNamespace(model_path="/models/Qwen3-30B-A3B"),
        frame_data={"gpu": gpu, "loads": loads, "prometheus": _prom()},
    )
    text = _render_text(overview.render_overview_header(ctx))
    assert "Qwen3-30B-A3B" in text
    assert "RTX 5090" in text
    assert "4316" in text and "8,633" in text


def test_resources_shows_vram_host_ram_and_cpu():
    gpu = SimpleNamespace(
        available=True,
        error=None,
        memory_used=14.92 * 1024,
        memory_total=15.51 * 1024,
        host_memory_used=20.66 * 1024,
        host_memory_total=26.40 * 1024,
        cpu_percent=83.3,
        cpu_cores=12,
    )
    text = _render_text(overview.render_resources(_ctx(frame_data={"gpu": gpu})))
    assert "VRAM" in text and "Host RAM" in text and "CPU" in text
    assert "10 / 12" in text


def test_resources_missing_host_metrics_shows_dash():
    gpu = SimpleNamespace(available=False, error=None, devices=[])
    text = _render_text(overview.render_resources(_ctx(frame_data={"gpu": gpu})))
    assert "—" in text


def test_session_latency_drops_percentiles_in_narrow_pane():
    """窄格子：延迟行不折行，从 p99 起往前丢分位数。"""

    class Prom:
        prompt_latency_avg = 0.523
        e2e_latency_avg = 5.23
        queue_latency_avg = 0.002
        gauges = {}

        def percentile(self, histogram, q):
            return {0.5: 0.4, 0.95: 1.7, 0.99: 1.94}[q]

    loads = SimpleNamespace(num_running_reqs=1, num_waiting_reqs=0, token_usage=0.16)
    ctx = overview.RenderContext(
        width=40, height=8, frame_data={"loads": loads, "prometheus": Prom()}
    )
    text = _render_text(overview.render_session_latency(ctx))
    lines = [line for line in text.splitlines() if "avg" in line]
    assert lines and all(len(line) <= 40 for line in lines)
    assert "p99=" not in text  # 40 列放不下三个分位数


def test_session_latency_shows_latency_rows():
    loads = SimpleNamespace(num_running_reqs=3, num_waiting_reqs=0, token_usage=0.499)
    text = _render_text(
        overview.render_session_latency(_ctx(frame_data={"loads": loads, "prometheus": _prom()}))
    )
    assert "3" in text
    assert "avg" in text
    assert "0.82s" in text or "820ms" in text


def test_recent_requests_table_from_tracker():
    tracker = SimpleNamespace(
        rows=lambda limit=None, *, include_idle=False: [
            SimpleNamespace(
                sid="s0001",
                state="active",
                phase="decode",
                tokens_est=682,
                started_at=990.0,
                source="inferred",
            )
        ]
    )
    text = _render_text(overview.render_recent_requests(_ctx(frame_data={"sessions": tracker})))
    assert "s0001" in text
    assert "682" in text
    assert "inferred" in text


def test_recent_requests_empty():
    tracker = SimpleNamespace(rows=lambda limit=None, *, include_idle=False: [])
    text = _render_text(overview.render_recent_requests(_ctx(frame_data={"sessions": tracker})))
    assert "No session" in text or "暂无" in text


def test_throughput_chart_height_follows_card_height():
    history = MetricHistory()
    for value in (80.0, 98.9, 201.1, 120.0):
        history.push("gen_tps", value)
    for height in (6, 7, 12):
        ctx = overview.RenderContext(
            frame=1,
            now=1000.0,
            width=60,
            height=height,
            frame_data={"prometheus": _prom()},
            history=history,
        )
        text = _render_text(overview.render_decode(ctx))
        # 标题 1 行 + 大数字 1 行 + chart_height（height-4）行，正好填满卡片内容区
        assert len(text.splitlines()) == height - 2
        chart_lines = [
            line for line in text.splitlines()
            if any("\u2800" <= ch <= "\u28ff" for ch in line)
        ]
        assert chart_lines


def test_recent_requests_rows_limit_scales_with_height():
    limits: list[int] = []

    def rows(limit=None, *, include_idle=False):
        limits.append(int(limit or 0))
        return [
            SimpleNamespace(
                sid=f"s{i:04d}",
                state="idle",
                phase="prefill",
                tokens_est=100,
                started_at=990.0,
                source="inferred",
            )
            for i in range(int(limit or 0))
        ]

    tracker = SimpleNamespace(rows=rows)
    for height, expected in ((5, 1), (6, 2), (13, 8), (31, 26)):
        ctx = overview.RenderContext(
            frame=1,
            now=1000.0,
            width=60,
            height=height,
            frame_data={"sessions": tracker},
        )
        _render_text(overview.render_recent_requests(ctx))
        assert limits[-1] == expected


def test_sample_host_fills_psutil_metrics(monkeypatch):
    fake = types.SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(used=20 * 1024**3, total=26 * 1024**3),
        cpu_percent=lambda interval=None: 83.3,
        cpu_count=lambda logical=True: 12,
    )
    monkeypatch.setitem(sys.modules, "psutil", fake)
    snapshot = GpuSnapshot()
    GpuSource()._sample_host(snapshot)
    assert snapshot.host_memory_total == pytest.approx(26 * 1024)
    assert snapshot.host_memory_used == pytest.approx(20 * 1024)
    assert snapshot.cpu_percent == 83.3
    assert snapshot.cpu_cores == 12


def test_sample_host_failure_keeps_gpu_snapshot(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace(virtual_memory=_boom))
    snapshot = GpuSnapshot(available=True, backend="pynvml")
    GpuSource()._sample_host(snapshot)
    assert snapshot.available is True
    assert snapshot.host_memory_total is None


def _boom():
    raise OSError("no psutil")


def test_overview_preset_lists_only_registered_panes():
    specs = {spec.id: spec for spec in build_default_panes()}
    assert set(LAYOUT_PRESETS["overview"]) <= set(specs)
    assert all(not specs[pid].enabled_by_default for pid in LAYOUT_PRESETS["overview"])
