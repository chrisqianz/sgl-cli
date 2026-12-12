"""采集线程（ADR-2）。

一条采集线程按 ``refresh_ms`` 拉一帧，喂给 :class:`MetricHistory`，把帧号 +1 并唤醒渲染线程。
渲染线程**永不**做网络请求 —— 它只等"有没有新帧"，因此按键响应与网络延迟彻底解耦：
服务端卡住、``/v1/loads`` 慢、甚至整个 sglang 挂了，界面依然能按键退出、依然显示"数据已冻结"。

失败处理：遥测源本身不抛异常（只标 ``degraded``），所以这里把"连续空帧"当作降速信号，
对已死的服务端做指数退避（最多 8×间隔），避免把日志刷满、把 CPU 打满。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Any

from ...metrics.history import MetricHistory

if TYPE_CHECKING:  # pragma: no cover
    from ...server.manager import ServerHandle

logger = logging.getLogger(__name__)

DEFAULT_INTERVAL = 1.0
MAX_INTERVAL_FACTOR = 8

# 帧里的字段 → 历史序列名。panes 只认序列名，改采集口径时只需要动这张表。
SERIES_MAP: tuple[tuple[str, str, str], ...] = (
    ("loads", "num_running_reqs", "running"),
    ("loads", "num_queue_reqs", "queue"),
    ("loads", "num_waiting_reqs", "waiting"),
    ("loads", "token_usage", "token_usage"),
    ("prometheus", "prompt_throughput", "prompt_tps"),
    ("prometheus", "generation_throughput", "gen_tps"),
    ("prometheus", "request_throughput", "req_tps"),
    ("prometheus", "prompt_latency_avg", "ttft_ms"),
    ("prometheus", "e2e_latency_avg", "e2e_ms"),
    ("prometheus", "queue_latency_avg", "queue_ms"),
    ("gpu", "average_utilization", "gpu_util"),
)

# 需要 ×1000（秒 → 毫秒）的序列
SCALED_MS = ("ttft_ms", "e2e_ms", "queue_ms")


class TelemetryCollector:
    """后台采集器。

    用法::

        collector = TelemetryCollector(handle, interval=1.0)
        collector.start()
        frame = 0
        while True:
            frame = collector.wait_for_frame(frame, timeout=2.0)
            data = collector.snapshot()
    """

    def __init__(
        self,
        handle: ServerHandle | None,
        *,
        interval: float = DEFAULT_INTERVAL,
        history_length: int = 600,
    ) -> None:
        self._handle = handle
        self._base_interval = max(0.2, float(interval))
        self._interval = self._base_interval
        self._history = MetricHistory(history_length=history_length)

        self._lock = threading.Lock()
        self._wakeup = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._thread: threading.Thread | None = None

        self._frame = 0
        self._frame_data: dict[str, Any] = {}
        self._empty_streak = 0
        self._errors = 0
        self._polls = 0
        self._last_poll = 0.0
        self._last_error: str = ""
        self._last_duration = 0.0
        self.server_gone = False

    # ---- 生命周期 ----

    def start(self) -> TelemetryCollector:
        """启动采集线程（重复调用是幂等的）。"""
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="sgl-cli-collector", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 3.0) -> None:
        """停止并 join。超时不抛异常 —— 关不掉一个卡住的采集线程不应该阻止用户退出。"""
        self._stop.set()
        with self._wakeup:
            self._wakeup.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._thread = None

    def set_handle(self, handle: ServerHandle | None) -> None:
        """换绑句柄（重启服务后复用同一个看板）。"""
        with self._lock:
            self._handle = handle
            self.server_gone = False
            self._empty_streak = 0
            self._interval = self._base_interval
            self._wakeup.notify_all()

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()
        with self._wakeup:
            self._wakeup.notify_all()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    # ---- 读取 ----

    @property
    def history(self) -> MetricHistory:
        return self._history

    @property
    def frame(self) -> int:
        with self._lock:
            return self._frame

    @property
    def interval(self) -> float:
        with self._lock:
            return self._interval

    @property
    def stats(self) -> dict[str, Any]:
        """状态栏用的自监控数据：让"看板自己不新鲜了"这种问题一眼可见。"""
        with self._lock:
            return {
                "frame": self._frame,
                "polls": self._polls,
                "errors": self._errors,
                "interval": round(self._interval, 3),
                "last_poll": self._last_poll,
                "last_duration": round(self._last_duration, 3),
                "last_error": self._last_error,
                "empty_streak": self._empty_streak,
                "server_gone": self.server_gone,
                "paused": self._paused.is_set(),
            }

    def snapshot(self) -> dict[str, Any]:
        """取当前帧（浅拷贝，避免渲染时线程又在改）。"""
        with self._lock:
            return dict(self._frame_data)

    def wait_for_frame(self, previous: int, timeout: float = 2.0) -> int:
        """等待帧号超过 ``previous``；超时则原样返回（渲染线程据此仍能按时重绘状态栏）。"""
        deadline = time.monotonic() + timeout
        with self._wakeup:
            while self._frame <= previous and not self._stop.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._wakeup.wait(remaining)
            return self._frame

    def refresh_now(self) -> None:
        """按键 ``r``：立刻采一帧，不等下一个周期。"""
        with self._wakeup:
            self._wakeup.notify_all()

    # ---- 线程主体 ----

    def _loop(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            if not self._paused.is_set():
                self._poll_once()
            with self._wakeup:
                # 等下一个周期；pause/refresh_now 会提前唤醒
                self._wakeup.wait(max(0.05, self._interval - (time.monotonic() - started)))
        logger.debug("collector loop ended")

    def _poll_once(self) -> None:
        handle = self._handle
        if handle is None:
            return
        started = time.monotonic()
        try:
            frame = handle.poll()
            error = ""
        except Exception as exc:  # noqa: BLE001 - 采集线程必须永不崩
            frame, error = {}, f"{type(exc).__name__}: {exc}"
            logger.debug("collector poll failed", exc_info=True)
        duration = time.monotonic() - started

        empty = _is_empty_frame(frame)
        with self._wakeup:
            self._polls += 1
            self._last_poll = time.time()
            self._last_duration = duration
            self._last_error = error
            if error or empty:
                self._errors += 1 if error else 0
                self._empty_streak += 1
                # 连续拿不到数据 → 指数退避，最多 8 倍基础间隔
                self._interval = min(
                    self._base_interval * MAX_INTERVAL_FACTOR,
                    self._base_interval * (2 ** min(self._empty_streak // 3, 3)),
                )
            else:
                self._empty_streak = 0
                self._interval = self._base_interval
            if not empty:
                self._frame_data = frame
                self._frame += 1
                self._record(frame)
            if handle is not None and not handle.running:
                self.server_gone = True
            self._wakeup.notify_all()

    def _record(self, frame: dict[str, Any]) -> None:
        """把一帧的标量写进历史环形缓冲（None 由 RingSeries 自己跳过）。"""
        stamp = time.time()
        for section, attribute, series in SERIES_MAP:
            source = frame.get(section)
            if source is None:
                continue
            value = getattr(source, attribute, None)
            if value is not None and series in SCALED_MS:
                value = float(value) * 1000.0
            self._history.push(series, value, stamp=stamp)
        gpu = frame.get("gpu")
        if gpu is not None and getattr(gpu, "memory_used", None) is not None:
            self._history.push("gpu_mem_used", float(gpu.memory_used) / (1024**3), stamp=stamp)
        sessions = frame.get("sessions")
        if sessions is not None:
            summary = sessions.summary() if hasattr(sessions, "summary") else {}
            self._history.push("sessions", summary.get("active"), stamp=stamp)


def _is_empty_frame(frame: dict[str, Any]) -> bool:
    """一帧是否"什么遥测都没拿到"（用于退避判定，不代表服务端一定挂了）。"""
    if not frame:
        return True
    loads = frame.get("loads")
    prometheus = frame.get("prometheus")
    gpu = frame.get("gpu")
    if loads is not None and not getattr(loads, "is_empty", True):
        return False
    if prometheus is not None and not getattr(prometheus, "is_empty", True):
        return False
    if gpu is not None and getattr(gpu, "available", False):
        return False
    return True
