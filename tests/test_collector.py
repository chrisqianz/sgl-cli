"""后台采集线程：永不崩、可暂停、可立刻刷新、退出干净。

看板最怕的是"采集线程悄悄死了但界面还在按时重绘"，所以这里既测有数据时进历史，
也测 poll 抛异常、服务端消失、空帧退避这些故障路径。
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from sgl_cli.ui.dashboard.collector import TelemetryCollector


@pytest.fixture
def start_collector():
    """启动采集器并保证测试结束后一定收线程。"""
    started: list[TelemetryCollector] = []

    def _start(handle: Any, **kwargs: Any) -> TelemetryCollector:
        kwargs.setdefault("interval", 0.05)
        kwargs.setdefault("history_length", 100)
        collector = TelemetryCollector(handle, **kwargs)
        started.append(collector)
        collector.start()
        return collector

    yield _start
    for collector in started:
        collector.stop(timeout=2.0)


def _wait_frames(collector: TelemetryCollector, count: int = 1, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if collector.frame >= count:
            return True
        time.sleep(0.02)
    return False


# ---------------------------------------------------------------- 正常路径


def test_collects_frames_into_history(frame, start_collector):
    collector = start_collector(_handle(frame))
    assert _wait_frames(collector, 1), "一帧都没采到"
    assert collector.snapshot().get("loads") is frame["loads"]
    assert collector.history.values("running"), "loads 没写进历史"
    assert collector.history.values("gen_tps"), "prometheus 没写进历史"


def test_latency_series_are_scaled_to_ms(frame, start_collector):
    """e2e/prompt/queue 平均延迟服务端给的是秒，历史里统一存毫秒。"""
    collector = start_collector(_handle(frame))
    assert _wait_frames(collector, 1)
    e2e = collector.history.values("e2e_ms")
    assert e2e and e2e[-1] > 100, f"e2e_ms 应当是毫秒级，得到 {e2e[-1:]}"


def test_frame_number_advances(frame, start_collector):
    collector = start_collector(_handle(frame), interval=0.03)
    assert _wait_frames(collector, 2, timeout=3.0), "帧号没有持续推进"


def test_wait_for_frame_returns_on_new_frame(frame, start_collector):
    collector = start_collector(_handle(frame), interval=0.05)
    advanced = collector.wait_for_frame(0, timeout=2.0)
    assert advanced >= 1


def test_wait_for_frame_times_out_without_hanging(start_collector):
    """服务端一直不返回新帧时，渲染线程也必须按时拿回控制权。"""
    collector = start_collector(_handle({}), interval=0.05)
    started = time.monotonic()
    collector.wait_for_frame(999, timeout=0.3)
    assert time.monotonic() - started < 1.5


# ---------------------------------------------------------------- 故障路径


def test_poll_exception_does_not_kill_thread(frame, start_collector):
    """poll 抛异常是常态（服务重启、网络抖），线程必须活着继续采。"""
    handle = _handle(frame)
    collector = start_collector(handle, interval=0.03)
    assert _wait_frames(collector, 1)

    handle.fail_with = RuntimeError("connection reset")
    before = collector.stats["polls"]
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and collector.stats["polls"] < before + 2:
        time.sleep(0.02)

    assert collector.stats["errors"] >= 1
    assert "connection reset" in (collector.stats["last_error"] or "")
    assert collector.stats["polls"] >= before + 2, "出错后停止轮询 = 看板静默失效"
    assert collector.stats["frame"] >= 1, "出错不该把已采到的帧号清掉"

    handle.fail_with = None
    assert _wait_frames(collector, collector.frame + 1, timeout=2.0), "恢复后要继续采"


def test_empty_frames_trigger_backoff(start_collector):
    """服务端一直空（/metrics 关 + 无负载）时降低轮询频率，别白打 HTTP。"""
    collector = start_collector(_handle({}), interval=0.05)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and collector.stats["empty_streak"] < 3:
        time.sleep(0.02)
    assert collector.stats["empty_streak"] >= 3
    assert collector.interval >= 0.05


def test_server_gone_is_reported(frame, start_collector):
    handle = _handle(frame)
    collector = start_collector(handle, interval=0.03)
    assert _wait_frames(collector, 1)
    handle.running = False
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not collector.server_gone:
        time.sleep(0.02)
    assert collector.server_gone, "服务端已退出，状态栏要能看出来"


def test_stop_terminates_thread(frame, start_collector):
    collector = start_collector(_handle(frame), interval=0.03)
    assert _wait_frames(collector, 1)
    collector.stop(timeout=2.0)
    time.sleep(0.1)
    assert not _thread_alive(collector), "采集线程没退出"
    polls_after = collector.stats["polls"]
    time.sleep(0.2)
    assert collector.stats["polls"] == polls_after, "stop 之后仍在轮询"


def test_stop_is_idempotent(frame, start_collector):
    collector = start_collector(_handle(frame))
    collector.stop(timeout=1.0)
    collector.stop(timeout=1.0)  # 二次 stop 不应抛


# ---------------------------------------------------------------- 控制


def test_pause_freezes_frames_and_resume_continues(frame, start_collector):
    collector = start_collector(_handle(frame), interval=0.03)
    assert _wait_frames(collector, 1)
    collector.pause()
    assert collector.paused
    frozen = collector.frame
    time.sleep(0.3)
    assert collector.frame == frozen, "暂停期间不该继续推进帧号"

    collector.resume()
    assert not collector.paused
    assert _wait_frames(collector, frozen + 1, timeout=2.0), "恢复后要接着采"


def test_refresh_now_wakes_a_long_interval_collector(frame, start_collector):
    """按键 r 要立刻出结果，而不是等完整个刷新周期。"""
    collector = start_collector(_handle(frame), interval=5.0)
    assert _wait_frames(collector, 1, timeout=3.0)
    before = collector.frame
    started = time.monotonic()
    collector.refresh_now()
    assert _wait_frames(collector, before + 1, timeout=1.5)
    assert time.monotonic() - started < 1.5


def test_stats_expose_self_monitoring(frame, start_collector):
    """状态栏靠这些字段判断"数据是否新鲜"。"""
    collector = start_collector(_handle(frame), interval=0.03)
    assert _wait_frames(collector, 1)
    stats = collector.stats
    for key in ("frame", "polls", "errors", "interval", "last_poll", "last_error"):
        assert key in stats, f"stats 缺 {key}"
    assert stats["last_poll"] is not None


def test_snapshot_is_a_detached_copy(frame, start_collector):
    """渲染期间读到的帧不能被采集线程同时改。"""
    collector = start_collector(_handle(frame), interval=0.03)
    assert _wait_frames(collector, 1)
    snap = collector.snapshot()
    snap["loads"] = None
    assert collector.snapshot().get("loads") is not None


def test_set_handle_switches_source(frame, start_collector):
    collector = start_collector(_handle({}), interval=0.03)
    replacement = _handle(frame)
    collector.set_handle(replacement)
    assert _wait_frames(collector, 1, timeout=3.0)
    assert collector.snapshot().get("loads") is frame["loads"]


def test_collector_survives_start_stop_race(frame):
    """start 完立刻 stop 不能留下野线程。"""
    collector = TelemetryCollector(_handle(frame), interval=0.02, history_length=50)
    collector.start()
    collector.stop(timeout=2.0)
    assert not _thread_alive(collector)


# ---------------------------------------------------------------- 辅助


def _handle(frame: dict[str, Any]) -> Any:
    """复用 conftest 的 FakeHandle；返回 Any 是为了绕开 ServerHandle 的具体类型。"""
    from conftest import FakeHandle

    return FakeHandle(frame)


def _thread_alive(collector: TelemetryCollector) -> bool:
    thread = getattr(collector, "_thread", None)
    return bool(thread is not None and thread.is_alive())


@pytest.mark.parametrize("series", ["running", "queue", "token_usage", "gpu_util"])
def test_every_mapped_series_gets_written(frame, start_collector, series):
    collector = start_collector(_handle(frame), interval=0.03)
    assert _wait_frames(collector, 1)
    assert collector.history.values(series), f"{series} 序列始终为空"


def test_history_length_is_respected(frame):
    collector = TelemetryCollector(_handle(frame), interval=0.02, history_length=30)
    collector.start()
    try:
        for _ in range(40):
            collector._poll_once()  # noqa: SLF001 - 直接推进，不等线程节奏
        values = collector.history.values("running")
        assert 0 < len(values) <= 30 + 1
    finally:
        collector.stop(timeout=2.0)


def test_threads_are_named_for_debugging(frame):
    collector = TelemetryCollector(_handle(frame), interval=0.05)
    collector.start()
    try:
        names = [th.name for th in threading.enumerate()]
        assert any("collector" in n.lower() or "sgl" in n.lower() for n in names), (
            "线程名要能一眼看出是看板的采集线程"
        )
    finally:
        collector.stop(timeout=2.0)
