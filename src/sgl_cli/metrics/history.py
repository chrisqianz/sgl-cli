"""滚动历史序列 —— 面板 sparkline 的数据底座。

两个设计点：
- **固定容量**：长驻看板不能让内存无限涨，``maxlen`` 由
  ``ui.dashboard.history_length`` 控制。
- **降采样**：600 个原始点画不进 20 列宽的 sparkline。``sample(n)`` 用
  均值分桶（不是等间隔抽样），避免丢掉毛刺峰值。
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Iterable, Sequence


class RingSeries:
    """单个指标的滚动序列（带时间戳）。线程安全。"""

    def __init__(self, name: str, *, maxlen: int = 600) -> None:
        self.name = name
        self.maxlen = max(2, int(maxlen))
        self._values: deque[float] = deque(maxlen=self.maxlen)
        self._stamps: deque[float] = deque(maxlen=self.maxlen)
        self._lock = threading.Lock()

    def push(self, value: float | None, *, stamp: float | None = None) -> None:
        """记录一个点；``None`` 表示该帧未采集到 —— 跳过而非记 0，避免拖平曲线。"""
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return
        with self._lock:
            self._values.append(float(value))
            self._stamps.append(stamp if stamp is not None else time.time())

    def __len__(self) -> int:
        with self._lock:
            return len(self._values)

    @property
    def values(self) -> list[float]:
        with self._lock:
            return list(self._values)

    @property
    def stamps(self) -> list[float]:
        with self._lock:
            return list(self._stamps)

    def last(self, n: int = 1) -> list[float]:
        with self._lock:
            return list(self._values)[-n:] if n > 0 else []

    def latest(self) -> float | None:
        with self._lock:
            return self._values[-1] if self._values else None

    def previous(self) -> float | None:
        with self._lock:
            return self._values[-2] if len(self._values) >= 2 else None

    def sample(self, n: int) -> list[float]:
        """降采样到至多 ``n`` 个点（均值分桶，保留首尾极值）。"""
        values = self.values
        if n <= 0 or not values:
            return []
        if len(values) <= n:
            return values
        buckets: list[float] = []
        size = len(values) / n
        for index in range(n):
            start = int(index * size)
            stop = max(int((index + 1) * size), start + 1)
            chunk = values[start:stop]
            buckets.append(sum(chunk) / len(chunk) if chunk else values[start])
        return buckets

    def window(self, seconds: float) -> list[float]:
        """最近 ``seconds`` 秒内的点。"""
        cutoff = time.time() - seconds
        with self._lock:
            return [v for v, s in zip(self._values, self._stamps, strict=False) if s >= cutoff]

    def rate(self, span: float = 10.0) -> float | None:
        """最近 ``span`` 秒的平均每秒增量（计数器差分）。"""
        cutoff = time.time() - span
        with self._lock:
            points = [
                (s, v) for v, s in zip(self._values, self._stamps, strict=False) if s >= cutoff
            ]
        if len(points) < 2:
            return None
        (t0, v0), (t1, v1) = points[0], points[-1]
        dt = t1 - t0
        if dt <= 0:
            return None
        delta = v1 - v0
        return delta / dt if delta >= 0 else 0.0

    def peak(self) -> float | None:
        with self._lock:
            return max(self._values) if self._values else None

    def average(self) -> float | None:
        with self._lock:
            return sum(self._values) / len(self._values) if self._values else None

    def clear(self) -> None:
        with self._lock:
            self._values.clear()
            self._stamps.clear()


class MetricHistory:
    """一组命名序列的集合；collector 每帧 push，pane 按名字取。"""

    def __init__(self, *, history_length: int = 600) -> None:
        self.history_length = max(30, int(history_length))
        self._series: dict[str, RingSeries] = {}
        self._lock = threading.Lock()

    def series(self, name: str) -> RingSeries:
        with self._lock:
            existing = self._series.get(name)
            if existing is None:
                existing = RingSeries(name=name, maxlen=self.history_length)
                self._series[name] = existing
            return existing

    def push(self, name: str, value: float | None, *, stamp: float | None = None) -> None:
        self.series(name).push(value, stamp=stamp)

    def push_many(self, values: dict[str, float | None], *, stamp: float | None = None) -> None:
        for name, value in values.items():
            self.push(name, value, stamp=stamp)

    def values(self, name: str) -> list[float]:
        return self.series(name).values

    def spark(self, name: str, width: int = 20) -> list[float]:
        return self.series(name).sample(width)

    def latest(self, name: str) -> float | None:
        return self.series(name).latest()

    def rate(self, name: str, span: float = 10.0) -> float | None:
        return self.series(name).rate(span)

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._series)

    def reset(self) -> None:
        with self._lock:
            for series in self._series.values():
                series.clear()


def moving_average(values: Sequence[float], window: int = 5) -> list[float]:
    """简单移动平均；窗口 > 数据长度时退化为整体均值。"""
    if not values or window <= 1:
        return list(values)
    out: list[float] = []
    for index in range(len(values)):
        start = max(0, index - window + 1)
        chunk = values[start : index + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def percentile(values: Iterable[float], q: float) -> float | None:
    """最近邻分位数（样本量小，够用即可，不做插值）。"""
    items = sorted(v for v in values if v is not None)
    if not items:
        return None
    index = min(int(round(min(max(q, 0.0), 1.0) * (len(items) - 1))), len(items) - 1)
    return items[index]
