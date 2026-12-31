"""快照数据模型 —— collector 与 pane 之间的唯一契约。

设计约束：
- **字段名与 ``/v1/loads`` 对齐**，pane 不关心数据来自 HTTP 还是日志。
- 数值字段一律 ``float | None``，``None`` = 未采集（与"采集到 0"区分），渲染层据此
  显示 ``—`` 而不是 ``0``。
- 每个来源带 ``source`` / ``error`` / ``degraded``，让 UI 能说"这块为什么没数"。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

UNAVAILABLE = "—"


def _first(mapping: dict[str, Any], *names: str, cast=float):
    """按候选名取第一个存在的数值字段（兼容字段改名 / 别名）。"""
    for name in names:
        if name not in mapping or mapping[name] is None:
            continue
        raw = mapping[name]
        if isinstance(raw, bool):
            continue
        try:
            return cast(raw)
        except (TypeError, ValueError):
            continue
    return None


@dataclass
class LoadSnapshot:
    """一次 ``/v1/loads`` 轮询的结果（或日志兜底得到的等价子集）。"""

    timestamp: float = field(default_factory=time.time)

    # 并发 —— 字段名逐个对过 sglang ``srt/managers/load_snapshot.py`` 的
    # ``class LoadSnapshot``（/v1/loads 的元素）与 ``srt/observability/metrics_collector.py``
    # （/metrics 的 gauge 名）。**别再往里加没在那两个文件里核对过的字段**：
    # 曾经写过 num_streaming_sessions / num_prefill_queue_reqs / count_running 等
    # 几个 sglang 根本不发的名字，结果看板上对应行永远是空，还不报错。
    num_running_reqs: int | None = None
    # 等待队列总数：/metrics 叫 ``num_queue_reqs``（QueueCount.total），
    # /v1/loads 用 ``queues.waiting`` 表达同一概念 —— 这里统一收成一个字段。
    num_queue_reqs: int | None = None
    num_waiting_reqs: int | None = None
    # 已到达前端、还没进调度器的请求（只有 /v1/loads 有）
    num_unreceived_reqs: int | None = None
    # grammar 队列（约束解码排队）：两边都有，/metrics 叫 num_grammar_queue_reqs
    num_grammar_queue_reqs: int | None = None

    # 引擎自报口径（都是瞬时值，不用差分）
    gen_throughput: float | None = None  # 输出 tok/s，sglang 自己算的
    cache_hit_rate: float | None = None  # prefix cache 命中率
    scheduler_utilization: float | None = None  # 调度器忙碌比
    num_used_tokens: int | None = None

    # 队列细分（/v1/loads 的 ``queues`` 分节：waiting/grammar/paused/retracted/prealloc_ready）
    queues: dict[str, int] = field(default_factory=dict)

    # KV 池 / 内存
    token_usage: float | None = None
    memory: dict[str, float] = field(default_factory=dict)

    # 规格与限制
    max_total_tokens: int | None = None
    max_running_requests: int | None = None

    # 多引擎
    dp_rank: int | None = None
    disaggregation_mode: str | None = None

    # 采样元信息
    source: str = "loads"  # loads | log | none
    error: str | None = None
    degraded: bool = False
    # 日志兜底得到的吞吐（仅 source=="log" 时有意义）
    generation_throughput_log: float | None = None

    @property
    def is_empty(self) -> bool:
        return self.source == "none"

    @property
    def queue_pressure(self) -> bool:
        """排队中且有等待 —— 并发面板的告警条件。"""
        return bool(self.num_queue_reqs) and bool(
            (self.num_waiting_reqs or 0) + (self.num_running_reqs or 0)
        )

    @classmethod
    def from_payload(cls, payload: dict[str, Any], *, source: str = "loads") -> LoadSnapshot:
        """从 ``/v1/loads`` 响应构造（对未知字段宽容，缺失即 ``None``）。"""
        item = payload
        loads = payload.get("loads")
        if isinstance(loads, list) and loads and isinstance(loads[0], dict):
            item = loads[0]

        def n(*names, cast=float):
            return _first(item, *names, cast=cast)

        def bucket(name):
            value = item.get(name)
            return dict(value) if isinstance(value, dict) else {}

        queues = bucket("queues")
        return cls(
            num_running_reqs=_maybe_int(n("num_running_reqs", "num_running_requests")),
            # 两个来源的名字不同，语义相同（等待队列总数）：/metrics 侧直接是
            # num_queue_reqs，/v1/loads 侧在 queues.waiting。
            num_queue_reqs=_maybe_int(n("num_queue_reqs")) or _maybe_int(queues.get("waiting")),
            num_waiting_reqs=_maybe_int(n("num_waiting_reqs")),
            num_unreceived_reqs=_maybe_int(n("num_unreceived_reqs")),
            num_grammar_queue_reqs=_maybe_int(n("num_grammar_queue_reqs"))
            or _maybe_int(queues.get("grammar")),
            gen_throughput=n("gen_throughput"),
            cache_hit_rate=n("cache_hit_rate"),
            scheduler_utilization=n("utilization"),
            num_used_tokens=_maybe_int(n("num_used_tokens")),
            queues={k: int(v) for k, v in queues.items() if isinstance(v, (int, float))},
            token_usage=n("token_usage", "kv_cache_usage"),
            memory={
                k: float(v)
                for k, v in (item.get("memory") or {}).items()
                if isinstance(v, (int, float))
            },
            # 真字段是顶层 ``max_total_num_tokens``；容量也在 ``memory.token_capacity``
            # （MemoryMetrics），旧名 ``max_total_tokens`` 只做兼容。
            max_total_tokens=_maybe_int(n("max_total_num_tokens", "max_total_tokens"))
            or _maybe_int((item.get("memory") or {}).get("token_capacity")),
            max_running_requests=_maybe_int(n("max_running_requests")),
            dp_rank=_maybe_int(n("dp_rank")),
            disaggregation_mode=(
                str(item["disaggregation_mode"]) if item.get("disaggregation_mode") else None
            ),
            source=source,
        )

    def to_dict(self) -> dict[str, Any]:
        """给 ``--json`` 用。字段名与 ``/v1/loads`` 保持一致，外部可直接管道处理。"""
        return asdict(self)


@dataclass
class PrometheusSample:
    """一次 ``/metrics`` 抓取的结果。"""

    timestamp: float = field(default_factory=time.time)
    counters: dict[str, float] = field(default_factory=dict)
    gauges: dict[str, float] = field(default_factory=dict)
    prompt_latency_sum: float = 0.0
    prompt_latency_count: float = 0.0
    e2e_latency_sum: float = 0.0
    e2e_latency_count: float = 0.0
    queue_latency_sum: float = 0.0
    queue_latency_count: float = 0.0
    histogram_counts: dict[str, dict[float, float]] = field(default_factory=dict)
    source: str = "prometheus"
    error: str | None = None
    degraded: bool = False

    # ---- 由 collector 计算后回填（速率类必须差分，不能直接显示累计值）----

    prompt_throughput: float | None = None
    generation_throughput: float | None = None
    request_throughput: float | None = None
    prompt_latency_avg: float | None = None
    e2e_latency_avg: float | None = None
    queue_latency_avg: float | None = None

    @property
    def is_empty(self) -> bool:
        return not self.counters and not self.gauges

    def percentile(self, name: str, q: float) -> float | None:
        """从 histogram _bucket 累积分布估算分位数（线性插值）。"""
        buckets = self.histogram_counts.get(name)
        if not buckets:
            return None
        ordered = sorted(buckets.items())
        total = ordered[-1][1]
        if total <= 0:
            return None
        target = total * min(max(q, 0.0), 1.0)
        # prev_count = 上一档的累积个数，prev_bound = 上一档的 le 边界（别混）
        prev_count, prev_bound = 0.0, 0.0
        for le, cumulative in ordered:
            if cumulative >= target:
                if cumulative == prev_count:
                    return le
                frac = (target - prev_count) / (cumulative - prev_count)
                return prev_bound + (le - prev_bound) * frac
            prev_count, prev_bound = cumulative, le
        return ordered[-1][0]

    def to_dict(self) -> dict[str, Any]:
        """给 ``--json`` 用；吞吐与延迟均值都是采集器回填后的值。"""
        return asdict(self)


@dataclass
class GpuSnapshot:
    """本地 GPU 采样（不依赖服务端，故 /metrics 关闭时也亮）。"""

    timestamp: float = field(default_factory=time.time)
    available: bool = False
    backend: str = "psutil"  # pynvml | nvidia-smi | psutil | none
    devices: list[dict[str, Any]] = field(default_factory=list)
    memory_used: float | None = None
    memory_total: float | None = None
    # 主机指标（psutil，单位 MiB 与显存同口径）：不依赖 GPU 后端，
    # overview 的 Resource usage 用；拿不到时留 None，面板显示 —。
    host_memory_used: float | None = None
    host_memory_total: float | None = None
    cpu_percent: float | None = None  # 0-100，全部逻辑核的平均忙碌度
    cpu_cores: int | None = None
    error: str | None = None

    @property
    def memory_ratio(self) -> float | None:
        if not self.memory_total:
            return None
        return min(max((self.memory_used or 0.0) / self.memory_total, 0.0), 1.0)

    @property
    def average_utilization(self) -> float | None:
        values = [float(d["utilization"]) for d in self.devices if d.get("utilization") is not None]
        return sum(values) / len(values) if values else None

    def to_dict(self) -> dict[str, Any]:
        """给 ``--json`` 用。"""
        return asdict(self)


@dataclass
class EngineLogEvent:
    """从引擎日志抽出的可跨帧累积事件（看板专用，不进会话日志流）。"""

    timestamp: float
    kind: str  # batch | milestone | session
    phase: str | None = None  # decode | prefill
    fields: dict[str, float] = field(default_factory=dict)
    name: str | None = None  # milestone 名
    raw: str = ""


def _maybe_int(value):
    return int(value) if value is not None else None
