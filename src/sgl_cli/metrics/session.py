"""并发会话跟踪（推断式）。

诚实声明：SGLang **不暴露请求级会话表** —— ``/v1/loads`` 只给聚合计数
（``num_running_reqs`` / ``num_waiting_reqs`` / ``num_unreceived_reqs`` 与 ``queues``
分节），``/metrics`` 只有计数器、gauge 与直方图，而且 ``num_streaming_sessions``
还要开了 ``enable_streaming_session`` 才有。所以本模块做的是"从聚合量与日志事件推断出可读的
会话行”，用于
:class:`~sgl_cli.ui.dashboard.panes.load.render_session` 展示，
每条都带 ``source`` 说明它是**观测值**还是**推断值**，不当作权威数据。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from .snapshot import EngineLogEvent, LoadSnapshot

ACTIVE_WORDS = ("active", "running", "decode")
IDLE_TIMEOUT_SECONDS = 120.0
MAX_ROWS = 64


@dataclass
class SessionRow:
    """一条推断出来的会话。"""

    sid: str
    state: str = "active"  # active | draining | idle | aborted
    started_at: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    phase: str | None = None
    tokens_est: int | None = None
    source: str = "inferred"

    @property
    def age(self) -> float:
        return max(0.0, time.time() - self.started_at)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sid": self.sid,
            "state": self.state,
            "age": self.age,
            "phase": self.phase,
            "tokens_est": self.tokens_est,
            "source": self.source,
        }


class SessionTracker:
    """把聚合计数与日志事件合成会话视图。

    Args:
        idle_timeout: 超过这么久没有新证据的会话标记为 ``idle`` 并退出列表。
        max_rows: 内存中保留的最大行数。
    """

    def __init__(
        self, *, idle_timeout: float = IDLE_TIMEOUT_SECONDS, max_rows: int = MAX_ROWS
    ) -> None:
        self.idle_timeout = idle_timeout
        self.max_rows = max_rows
        self._rows: dict[str, SessionRow] = {}
        self._counter = 0
        self._lock = threading.Lock()
        self.peak_active: int = 0
        self.total_seen: int = 0
        self.aborted: int = 0
        self.last_counts: dict[str, int] = {}

    # ---- 更新 ----

    def update(
        self,
        *,
        snapshot: LoadSnapshot | None = None,
        events: Iterable[EngineLogEvent] = (),
        now: float | None = None,
    ) -> None:
        """每帧调用一次。以 ``snapshot`` 的聚合数为准对齐行数，日志事件做补充。"""
        now = now if now is not None else time.time()
        with self._lock:
            for event in events:
                self._apply_event(event, now)
            observed = self._observed_active(snapshot)
            self._align(observed, snapshot, now)
            self._expire(now)
            self.peak_active = max(self.peak_active, len(self._active()))

    def _observed_active(self, snapshot: LoadSnapshot | None) -> int | None:
        """并发活跃数直接用引擎报的 running —— 不再猜会话数。

        ``sglang:num_streaming_sessions`` 只在开了 ``enable_streaming_session`` 时
        才创建（metrics_collector.py:861），平时拿不到；拿不到就当作没这个维度，
        比编一个数强。
        """
        if snapshot is None or snapshot.is_empty:
            return None
        if snapshot.num_running_reqs is not None:
            return int(snapshot.num_running_reqs)
        return None

    def _apply_event(self, event: EngineLogEvent, now: float) -> None:
        if event.kind != "session":
            if event.kind == "batch" and event.fields:
                self._touch_phase(event, now)
            return
        if event.name == "abort":
            self.aborted += 1
            victim = self._oldest_active()
            if victim is not None:
                victim.state = "aborted"
                victim.last_seen = now
            return
        if event.name == "arrival":
            self._spawn(now, source="log")

    def _touch_phase(self, event: EngineLogEvent, now: float) -> None:
        """batch 行说明引擎正在 prefill/decode —— 给本帧的活跃会话贴相位。

        真实 sglang 的 decode 行是 ``#full token: 67328, #running-req: 3``：批内
        **总** KV token 数，不是单个会话的量。``/v1/loads`` 也没有请求级明细，
        所以按 running 数平均下去（四舍五入），并在窗口脚注里标明是推断值 ——
        之前只认旧键 ``#token``，真机上 ``tok`` 列永远空着。
        """
        rows = self._active()
        if not rows:
            return
        total = event.fields.get("batch_tokens")
        if total is None:
            total = event.fields.get("num_tokens")  # 旧格式日志的兜底
        running = event.fields.get("num_running_reqs")
        per_row: int | None = None
        if total is not None:
            divisor = int(running) if running else len(rows)
            per_row = int(float(total) / max(1, divisor))
        for row in rows:
            row.phase = event.phase or row.phase
            row.last_seen = now
            if per_row is not None:
                row.tokens_est = per_row

    def _align(self, observed: int | None, snapshot: LoadSnapshot | None, now: float) -> None:
        """把活跃行数对齐到服务端报告的聚合数。"""
        self.last_counts = _counts_of(snapshot)
        if observed is None:
            return
        active = self._active()
        if len(active) < observed:
            for _ in range(observed - len(active)):
                self._spawn(now, source="loads")
            return
        if len(active) > observed:
            # 关闭最久没被刷新的行 —— 它们最可能是已完成的请求
            stale = sorted(active, key=lambda r: r.last_seen)[: len(active) - observed]
            for row in stale:
                row.state = "idle"
                row.last_seen = now

    def _spawn(self, now: float, *, source: str) -> None:
        if len(self._rows) >= self.max_rows:
            self._drop_oldest_idle()
        self._counter += 1
        self.total_seen += 1
        sid = f"s{self._counter:04d}"
        self._rows[sid] = SessionRow(sid=sid, started_at=now, last_seen=now, source=source)

    def _expire(self, now: float) -> None:
        stale = [
            sid
            for sid, row in self._rows.items()
            if row.state == "idle" and now - row.last_seen > self.idle_timeout
        ]
        for sid in stale:
            self._rows.pop(sid, None)

    def _drop_oldest_idle(self) -> None:
        candidates = [sid for sid, row in self._rows.items() if row.state != "active"]
        if not candidates:
            candidates = sorted(self._rows, key=lambda s: self._rows[s].last_seen)[:1]
        for sid in candidates[:1]:
            self._rows.pop(sid, None)

    # ---- 查询 ----

    def rows(self, limit: int | None = None, *, include_idle: bool = False) -> list[SessionRow]:
        """会话行：默认只看活跃；``include_idle`` 时把刚结束的（idle 期内）
        也算进来 —— ``最近请求`` 要看历史，光剩活跃行时空闲就是空表。"""
        with self._lock:
            pool = self._rows.values()
            if not include_idle:
                pool = (r for r in pool if r.state != "idle")
            ordered = sorted(
                pool,
                key=lambda r: (r.state != "active", -r.last_seen),
            )
            return ordered[:limit] if limit else ordered

    def summary(self) -> dict[str, Any]:
        with self._lock:
            active = self._active()
            return {
                "active": len(active),
                "total_seen": self.total_seen,
                "peak_active": self.peak_active,
                "aborted": self.aborted,
                "counts": dict(self.last_counts),
            }

    def reset(self) -> None:
        with self._lock:
            self._rows.clear()
            self._counter = 0
            self.peak_active = 0
            self.total_seen = 0
            self.aborted = 0
            self.last_counts = {}
            self._last_snapshot = None

    # ---- 内部 ----

    def _active(self) -> list[SessionRow]:
        return [r for r in self._rows.values() if r.state == "active"]

    def _oldest_active(self) -> SessionRow | None:
        active = self._active()
        return min(active, key=lambda r: r.started_at) if active else None


def _counts_of(snapshot: LoadSnapshot | None) -> dict[str, int]:
    """从快照抽并发计数（缺失的键不出现，面板据此显示 ``—``）。"""
    if snapshot is None or snapshot.is_empty:
        return {}
    pairs = {
        "running": snapshot.num_running_reqs,
        "queue": snapshot.num_queue_reqs,
        "waiting": snapshot.num_waiting_reqs,
        "unreceived": snapshot.num_unreceived_reqs,
    }
    return {k: int(v) for k, v in pairs.items() if v is not None}
