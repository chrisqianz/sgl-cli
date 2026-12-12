"""遥测层：``/v1/loads`` 快照、Prometheus 文本、日志解析、历史环形缓冲与会话推断。

设计约束（见 docs/DESIGN.md §6）：所有 ``fetch()`` / ``parse_*()`` 都不得抛异常，
解析失败一律降级为带 ``degraded`` / ``error`` 标记的快照，看板宁可显示 ``—`` 也不能黑屏。
"""

from .history import MetricHistory, RingSeries, moving_average, percentile
from .log_parser import (
    parse_batch_line,
    parse_batch_metrics,
    parse_kv_pairs,
    parse_line,
    parse_memory_line,
    parse_milestone,
    parse_session_line,
)
from .session import SessionRow, SessionTracker
from .snapshot import (
    UNAVAILABLE,
    EngineLogEvent,
    GpuSnapshot,
    LoadSnapshot,
    PrometheusSample,
)
from .sources import (
    E2E_LATENCY,
    PROMPT_LATENCY,
    QUEUE_LATENCY,
    GpuSource,
    LoadSource,
    LogSource,
    PrometheusSource,
    parse_prometheus_text,
)

__all__ = [
    "UNAVAILABLE",
    "EngineLogEvent",
    "GpuSnapshot",
    "LoadSnapshot",
    "PrometheusSample",
    "SessionRow",
    "SessionTracker",
    "RingSeries",
    "MetricHistory",
    "moving_average",
    "percentile",
    "parse_kv_pairs",
    "parse_line",
    "parse_batch_line",
    "parse_batch_metrics",
    "parse_milestone",
    "parse_session_line",
    "parse_memory_line",
    "parse_prometheus_text",
    "LoadSource",
    "PrometheusSource",
    "LogSource",
    "GpuSource",
    "PROMPT_LATENCY",
    "E2E_LATENCY",
    "QUEUE_LATENCY",
]
