"""日志行模型：解析、分级、环形缓冲。

看板日志面板消费 :class:`LogBuffer`（线程安全环形缓冲），尾部跟随由
:class:`~sgl_cli.server.process.ServerProcess` 的读取线程喂入。
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Iterable

# SGLang 日志前缀形如：[2026-12-10 07:52:14 DP0 TP2] ...
PREFIX_RE = re.compile(r"^\[(?P<stamp>[^\]]{10,40})\]\s*")
LEVEL_WORDS = ("DEBUG", "INFO", "WARNING", "WARN", "ERROR", "CRITICAL", "FATAL")

# 常见错误签名 → 让面板能把致命行单独高亮
CRITICAL_PATTERNS = (
    "CUDA out of memory",
    "OutOfMemoryError",
    "CUDA error",
    "NCCL",
    "Watchdog caught",
    "watchdog timeout",
    "Traceback (most recent call last)",
    "Address already in use",
    "Segmentation fault",
    "illegal memory access",
)


# uvicorn 访问日志：``INFO:     127.0.0.1:54504 - "GET /ready HTTP/1.1" 503 ...``。
# 这是服务端给**每个 HTTP 请求**打的一行 —— sgl-cli 每秒轮询一次 /ready，
# 启动期就会刷出一屏 503。它们不是引擎日志：落盘文件保留（排查要用），
# 但进度播报与看板默认不显示。
# 行首可能带落盘前缀 ``2026-12-31 10:16:07 [stdout] [2026-12-31 10:16:07] ``
# （看板尾读日志文件时：落盘前缀 + 引擎自己的时间戳），正则要允许任意多段
# ``[...]`` 前缀，否则 attach 模式下过滤失效（真机截图就是这样漏的）。
ACCESS_LOG_RE = re.compile(
    r"^\s*(?:\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} )?(?:\[[^\]]*\]\s*)*"
    r'INFO:\s+\S+:\d+ - "(?:GET|POST|PUT|DELETE|HEAD|OPTIONS) '
)


def is_access_log(line: str) -> bool:
    """是否 uvicorn 的 HTTP 访问日志行（每请求一行，非引擎状态变化）。"""
    return bool(ACCESS_LOG_RE.match(line))


def detect_level(line: str) -> str:
    """从一行日志推断级别。

    SGLang 经 ``logging`` 输出的行通常含 ``LEVEL`` 词；裸 ``print`` 行没有。
    命中 :data:`CRITICAL_PATTERNS` 的一律升为 ``error`` —— 缺级别不等于无异常。
    """
    probe = line[:400]
    upper = probe.upper()
    for pattern in CRITICAL_PATTERNS:
        if pattern.upper() in upper:
            return "error"
    for word in LEVEL_WORDS:
        # 词边界匹配，避免把 "information" 读成 INFO
        if re.search(rf"\b{word}\b", upper):
            return {"WARN": "warning", "FATAL": "error", "CRITICAL": "error"}.get(
                word, word.lower()
            )
    return "info"


@dataclass(slots=True)
class LogEntry:
    """一条日志。"""

    raw: str
    timestamp: float
    level: str = "info"
    source: str = "stdout"
    seq: int = 0
    # 已解析出的结构化字段（Prefill/Decode 批次），由 metrics.log_parser 填充
    event: dict = field(default_factory=dict)

    @property
    def is_event(self) -> bool:
        return bool(self.event)

    @property
    def event_kind(self) -> str:
        return str(self.event.get("kind", ""))

    def text(self) -> str:
        """渲染用文本：去掉冗长的时间戳前缀（面板自己显示时间）。"""
        stripped = PREFIX_RE.sub("", self.raw)
        return stripped if stripped.strip() else self.raw

    def stamp(self) -> str:
        return time.strftime("%H:%M:%S", time.localtime(self.timestamp))


def parse_line(line: str, *, timestamp: float | None = None, source: str = "stdout") -> LogEntry:
    """把一行原始输出转成 :class:`LogEntry`（不抛异常）。"""
    raw = line.rstrip("\r\n")
    return LogEntry(
        raw=raw,
        timestamp=timestamp if timestamp is not None else time.time(),
        level=detect_level(raw),
        source=source,
    )


class LogBuffer:
    """线程安全环形缓冲。

    ``append`` 由读取线程调用，``snapshot`` 由渲染线程调用。用 ``deque`` + 锁，
    不用 ``queue.Queue`` —— 渲染要的是"最近 N 条的视图"，不是消费式取出。
    """

    def __init__(self, maxlen: int = 2000) -> None:
        self._lines: Deque[LogEntry] = deque(maxlen=max(50, maxlen))
        self._lock = threading.Lock()
        self._seq = 0
        self._paused = False
        # 冻结时保留一份视图快照，避免冻结后仍被更新
        self._frozen: list[LogEntry] | None = None

    @property
    def maxlen(self) -> int:
        return self._lines.maxlen or 0

    def resize(self, maxlen: int) -> None:
        with self._lock:
            items = list(self._lines)
            self._lines = deque(items[-maxlen:], maxlen=max(50, maxlen))

    def append(self, entry: LogEntry) -> LogEntry:
        with self._lock:
            self._seq += 1
            entry.seq = self._seq
            self._lines.append(entry)
        return entry

    def append_raw(self, line: str, *, source: str = "stdout") -> LogEntry:
        return self.append(parse_line(line, source=source))

    def extend(self, lines: Iterable[str], *, source: str = "stdout") -> None:
        for line in lines:
            self.append_raw(line, source=source)

    def snapshot(self, *, limit: int | None = None) -> list[LogEntry]:
        """返回视图副本（渲染线程可安全遍历）。冻结时返回冻结时的内容。"""
        with self._lock:
            items = list(self._frozen if self._frozen is not None else self._lines)
        return items[-limit:] if limit else items

    def tail(self, n: int = 50) -> list[LogEntry]:
        return self.snapshot(limit=n)

    def filter(
        self,
        needle: str | None = None,
        *,
        level: str | None = None,
        event_only: bool = False,
        limit: int | None = None,
    ) -> list[LogEntry]:
        """按关键字 / 级别 / 仅批次事件过滤。

        空 needle 表示不过滤（返回全部），而非"匹配空串"。
        """
        lowered = needle.lower() if needle else None
        out: list[LogEntry] = []
        for entry in self.snapshot():
            if level and entry.level != level:
                continue
            if event_only and not entry.is_event:
                continue
            if lowered and lowered not in entry.raw.lower():
                continue
            out.append(entry)
        return out[-limit:] if limit else out

    # ---- 冻结 ----

    def freeze(self) -> None:
        with self._lock:
            self._paused = True
            self._frozen = list(self._lines)

    def resume(self) -> None:
        with self._lock:
            self._paused = False
            self._frozen = None

    @property
    def paused(self) -> bool:
        return self._paused

    def clear(self) -> None:
        with self._lock:
            self._lines.clear()
            self._frozen = None

    def __len__(self) -> int:
        with self._lock:
            return len(self._lines)
