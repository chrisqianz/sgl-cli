"""指标采集源：``/v1/loads``、``/metrics``、引擎日志、GPU。

统一约定：每个源的 ``fetch()`` **不抛异常**，失败时返回带 ``error`` / ``degraded``
的快照，由 collector 决定是否降级显示。理由：UI 刷新循环里任何一次网络抖动都不该
让看板崩掉（``/metrics`` 未开是常态，不是异常）。
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from typing import Any, Callable, Iterable

from ..server.client import ServerClient, ServerUnavailable
from .log_parser import parse_line
from .snapshot import EngineLogEvent, GpuSnapshot, LoadSnapshot, PrometheusSample

logger = logging.getLogger(__name__)

# 关注的 Prometheus 指标（前缀匹配，容忍 SGLang 改名）
COUNTER_PREFIXES = (
    "sglang:prompt_tokens_total",
    "sglang:generation_tokens_total",
    "sglang:num_requests_total",
    "sglang:num_aborted_requests_total",
    "sglang:num_retracted_requests_total",
    "sglang:cached_tokens_total",
)
GAUGE_PREFIXES = (
    # 名字全部对齐 sglang 当前实现（srt/observability/metrics_collector.py）。
    # 以前这里写着几个并不存在的名字（num_waiting_reqs / kv_unfinished_req_tokens /
    # num_pages_used），它们只会静默匹配不到，看板上对应字段就永远是空 —— 别再往里
    # 加没在 sglang 源码里核对过的指标。等待队列长度走 ``/v1/loads`` 的
    # ``num_waiting_reqs``，Prometheus 侧只有 ``num_queue_reqs``。
    "sglang:num_running_reqs",
    "sglang:num_queue_reqs",
    "sglang:num_grammar_queue_reqs",
    "sglang:num_paused_reqs",
    "sglang:num_streaming_sessions",
    "sglang:token_usage",
    "sglang:full_token_usage",
    "sglang:swa_token_usage",
    "sglang:gen_throughput",
    "sglang:cache_hit_rate",
    "sglang:num_used_tokens",
    "sglang:kv_available_tokens",
    "sglang:kv_evictable_tokens",
    "sglang:num_pages",
)
# 延迟直方图的名字基础见下方 ``LATENCY_BASES``（那三个常量先定义完才能引用）。
PROMPT_LATENCY = "sglang:time_to_first_token_seconds"
E2E_LATENCY = "sglang:e2e_request_latency_seconds"
QUEUE_LATENCY = "sglang:queue_time_seconds"
# 同一个直方图在 Prometheus 文本里展开成 ``_sum`` / ``_count`` / ``_bucket{le=...}``
# 三个名字，必须按前缀收；写全名会一个都匹不上，延迟面板永远是空。
LATENCY_BASES = (
    PROMPT_LATENCY,
    E2E_LATENCY,
    QUEUE_LATENCY,
    "sglang:per_stage_req_latency_seconds",
)

_SAMPLE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>[^\s]+)$"
)
_LE_RE = re.compile(r'(?:^|,)\s*le="(?P<le>[^"]+)"')


def parse_prometheus_text(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    """极简 Prometheus 文本解析：``name{labels} value`` → ``{name: [(labels, value)]}``。

    只取所需字段，注释/HELP/TYPE 行跳过；无法解析的行忽略（服务端格式演进不应导致崩溃）。
    """
    out: dict[str, list[tuple[dict[str, str], float]]] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE_RE.match(line)
        if not match:
            continue
        name = match.group("name")
        if not _interesting(name):
            continue
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        if value != value:  # NaN
            continue
        labels: dict[str, str] = {}
        raw_labels = match.group("labels")
        if raw_labels:
            for part in re.findall(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"', raw_labels):
                labels[part[0]] = part[1]
        out.setdefault(name, []).append((labels, value))
    return out


def _interesting(name: str) -> bool:
    """要不要留这一行。

    直方图必须按前缀匹配：同一个指标在文本里是 ``xxx_sum`` / ``xxx_count`` /
    ``xxx_bucket{le=...}`` 三个名字，写全名会一个都匹不上。
    """
    return (
        name.startswith(COUNTER_PREFIXES)
        or name.startswith(GAUGE_PREFIXES)
        or name.startswith(LATENCY_BASES)
    )


class LoadSource:
    """``/v1/loads`` —— 并发面板的主要数据源（免 --enable-metrics）。"""

    name = "loads"

    def __init__(self, client: ServerClient, *, include: str = "all") -> None:
        self.client = client
        self.include = include
        self.last_error: str | None = None

    def fetch(self) -> LoadSnapshot:
        try:
            payload = self.client.loads(include=self.include)
        except ServerUnavailable as exc:
            self.last_error = exc.reason
            return LoadSnapshot(source="none", error=exc.reason, degraded=True)
        except Exception as exc:  # noqa: BLE001 - 采集层不得冒泡
            self.last_error = str(exc)
            return LoadSnapshot(source="none", error=str(exc), degraded=True)
        if not payload:
            self.last_error = "empty loads payload"
            return LoadSnapshot(source="none", error=self.last_error, degraded=True)
        self.last_error = None
        return LoadSnapshot.from_payload(payload, source="loads")


# 吞吐由这三个累积计数器差值得来（名字已在 sglang
# ``srt/observability/metrics_collector.py`` 核对，不要凭印象加）。
COUNTER_THROUGHPUT = (
    ("sglang:prompt_tokens_total", "prompt_throughput"),
    ("sglang:generation_tokens_total", "generation_throughput"),
    ("sglang:num_requests_total", "request_throughput"),
)

# 延迟均值：窗口内 Δsum/Δcount，没有增量时退回 lifetime sum/count。
LATENCY_AVERAGES = (
    ("prompt_latency_avg", "prompt_latency_sum", "prompt_latency_count"),
    ("e2e_latency_avg", "e2e_latency_sum", "e2e_latency_count"),
    ("queue_latency_avg", "queue_latency_sum", "queue_latency_count"),
)


def _per_second(previous: float | None, current: float | None, dt: float) -> float | None:
    """两个累积计数的速率。服务重启会让计数回绕，此时返回 None 而不是负数。"""
    if previous is None or current is None or dt <= 0:
        return None
    delta = current - previous
    if delta < 0:
        return None
    return delta / dt


class PrometheusSource:
    """``/metrics`` —— 吞吐与延迟的唯一来源。未开 --enable-metrics 时永久 degraded。"""

    name = "prometheus"

    def __init__(
        self,
        client: ServerClient,
        *,
        enabled_hint: bool | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.client = client
        self.enabled_hint = enabled_hint
        self.unavailable = enabled_hint is False
        self.last_error: str | None = None
        # 上一帧的样本与时钟（monotonic）：吞吐是差值，必须有上一帧才能算。
        # 时钟可注入，单测才能把“隔了 4 秒”这种情形写成确定性的断言。
        self._clock = clock
        self._previous: PrometheusSample | None = None
        self._previous_at: float | None = None

    def fetch(self) -> PrometheusSample:
        if self.unavailable:
            return PrometheusSample(
                source="none", error="metrics disabled (--enable-metrics)", degraded=True
            )
        try:
            text = self.client.metrics_text()
        except ServerUnavailable as exc:
            self.unavailable = True
            self.last_error = exc.reason
            return PrometheusSample(source="none", error=exc.reason, degraded=True)
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            return PrometheusSample(source="none", error=str(exc), degraded=True)

        parsed = parse_prometheus_text(text)
        sample = PrometheusSample()
        for name, series in parsed.items():
            value = _sum_series(_totals_only(series))
            if name in COUNTER_PREFIXES or name.endswith("_total"):
                sample.counters[name] = value
            else:
                sample.gauges[name] = value
        # 延迟族单独处理：sum/count 求均值，bucket 累积分布求分位
        for key, base in (
            ("prompt", PROMPT_LATENCY),
            ("e2e", E2E_LATENCY),
            ("queue", QUEUE_LATENCY),
        ):
            total = parsed.get(f"{base}_sum")
            count = parsed.get(f"{base}_count")
            buckets = parsed.get(f"{base}_bucket")
            setattr(sample, f"{key}_latency_sum", _sum_series(total) if total else 0.0)
            setattr(sample, f"{key}_latency_count", _sum_series(count) if count else 0.0)
            if not buckets:
                continue
            # 同名多标签（多 DP rank）时按 le 累加成一条累积分布
            merged: dict[float, float] = {}
            for labels, value in buckets:
                le = labels.get("le")
                if le in (None, "+Inf"):
                    continue
                try:
                    bound = float(le)
                except ValueError:
                    continue
                merged[bound] = merged.get(bound, 0.0) + value
            if merged:
                sample.histogram_counts[base] = merged
        self.last_error = None
        self._derive(sample)
        return sample

    def _derive(self, sample: PrometheusSample) -> None:
        """回填吐吐与延迟均值。

        ``/metrics`` 只给累积量，所以**吐吐必须两帧差分**；没有上一帧时留 ``None``，
        面板显示「—」。延迟均值有 lifetime 兑底（``sum/count``），单帧也能出数，
        否则看板刚打开时延迟窗口会整片空白，看起来像坏了。
        """
        now = self._clock()
        previous = self._previous
        dt = (now - self._previous_at) if self._previous_at is not None else 0.0

        for counter_name, attribute in COUNTER_THROUGHPUT:
            if previous is None:
                continue
            setattr(
                sample,
                attribute,
                _per_second(
                    previous.counters.get(counter_name), sample.counters.get(counter_name), dt
                ),
            )

        for attribute, sum_attr, count_attr in LATENCY_AVERAGES:
            windowed: float | None = None
            if previous is not None and dt > 0:
                delta_sum = getattr(sample, sum_attr) - getattr(previous, sum_attr)
                delta_count = getattr(sample, count_attr) - getattr(previous, count_attr)
                if delta_sum > 0 and delta_count > 0:
                    windowed = delta_sum / delta_count
            total = getattr(sample, sum_attr)
            count = getattr(sample, count_attr)
            lifetime = (total / count) if (count and count > 0 and total > 0) else None
            setattr(sample, attribute, windowed if windowed is not None else lifetime)

        self._previous = sample
        self._previous_at = now


class LogSource:
    """引擎日志兜底源：从 LogBuffer 增量抽 batch / milestone 事件。

    只在 ``/metrics`` 不可用时提供吞吐与 running 数的近似值，并把 abort/arrival
    事件转成会话数的粗略估计（时间衰减）。
    """

    name = "log"

    def __init__(self, buffer, *, session_decay: float = 60.0, max_events: int = 512) -> None:
        self.buffer = buffer
        self.session_decay = session_decay
        self._cursor = 0
        self._events: deque[EngineLogEvent] = deque(maxlen=max_events)
        self._lock = threading.Lock()
        self._recent_arrivals: deque[float] = deque(maxlen=256)
        self.latest: dict[str, float] = {}

    def drain(self) -> list[EngineLogEvent]:
        """取走游标之后的新事件（幂等；``seq`` 由 buffer 单调递增保证）。"""
        entries = self.buffer.tail(400)
        fresh: list[EngineLogEvent] = []
        for entry in entries:
            if entry.seq <= self._cursor:
                continue
            self._cursor = max(self._cursor, entry.seq)
            event = self._extract(entry)
            if event:
                with self._lock:
                    self._events.append(event)
                fresh.append(event)
        return fresh

    def _extract(self, entry) -> EngineLogEvent | None:
        payload = entry.event or parse_line(entry.raw)
        if not payload:
            return None
        kind = payload.get("kind")
        if kind == "session":
            if payload.get("signal") == "arrival":
                self._recent_arrivals.append(entry.timestamp)
            return EngineLogEvent(
                entry.timestamp, "session", name=payload.get("signal"), raw=entry.raw
            )
        if kind == "milestone":
            return EngineLogEvent(
                entry.timestamp,
                "milestone",
                name=payload.get("name"),
                fields={
                    k: float(v)
                    for k, v in payload.items()
                    if isinstance(v, (int, float)) and k not in ("kind",)
                },
                raw=entry.raw,
            )
        if kind == "batch":
            fields = {k: float(v) for k, v in (payload.get("fields") or {}).items()}
            self.latest.update(fields)
            if payload.get("phase"):
                self.latest[f"phase_{payload['phase']}"] = 1.0
            return EngineLogEvent(
                entry.timestamp, "batch", phase=payload.get("phase"), fields=fields, raw=entry.raw
            )
        return None

    def estimate(self, *, now: float | None = None) -> LoadSnapshot:
        """把日志事件折算成 :class:`LoadSnapshot` 的子集（``source="log"``）。"""
        now = now if now is not None else time.time()
        with self._lock:
            recent = [e for e in self._events if now - e.timestamp <= 30.0]
        decode = [e for e in recent if e.kind == "batch" and e.phase == "decode"]
        snapshot = LoadSnapshot(source="log", degraded=True)
        if self.latest.get("num_running_reqs") is not None:
            snapshot.num_running_reqs = int(self.latest["num_running_reqs"])
        if self.latest.get("num_queue_reqs") is not None:
            snapshot.num_queue_reqs = int(self.latest["num_queue_reqs"])
        if self.latest.get("token_usage") is not None:
            snapshot.token_usage = float(self.latest["token_usage"])
        # 启动 banners 里的 ``max_total_num_tokens=`` 是真实容量，拿得到就用，
        # 来让 KV 窗口在没开 /metrics 时也有分母。
        if self.latest.get("max_total_tokens") is not None:
            snapshot.max_total_tokens = int(self.latest["max_total_tokens"])
        # 引擎自报口径：能在 /metrics 拿到就不去猜（num_streaming_sessions 这类
        # 条件才有的指标以前是拍脑袋编个值，看上去有数其实是假的）
        for gauge_name, attribute, cast in (
            ("num_grammar_queue_reqs", "num_grammar_queue_reqs", int),
            ("num_used_tokens", "num_used_tokens", int),
            ("gen_throughput", "gen_throughput", float),
            ("cache_hit_rate", "cache_hit_rate", float),
        ):
            value = self.latest.get(gauge_name)
            if value is not None:
                setattr(snapshot, attribute, cast(value))
        if decode:
            snapshot.generation_throughput_log = float(
                decode[-1].fields.get("generation_throughput", 0.0)
            )
        # 粗略会话数：近 decay 秒内出现过 arrival 且 running>0（只看日志的会话跟踪用）
        cutoff = now - self.session_decay
        arrivals = sum(1 for t in list(self._recent_arrivals) if t >= cutoff)
        snapshot.queues = {"recent_arrivals": arrivals} if arrivals else {}
        return snapshot

    @property
    def events(self) -> list[EngineLogEvent]:
        with self._lock:
            return list(self._events)

    def recent_events(self, limit: int = 120) -> list[EngineLogEvent]:
        """近期事件窗口（跳帧累积）。

        看板的批次节律图必须用这个而不是 :meth:`drain`：``drain`` 只返回游标之后的
        增量，引擎安静一帧就交空列表，调度窗口会在「idle」与「有负载」之间闪烁。
        """
        with self._lock:
            return list(self._events)[-limit:]

    def milestones(self) -> list[EngineLogEvent]:
        return [e for e in self.events if e.kind == "milestone"]


class GpuSource:
    """本地 GPU 采样：pynvml → nvidia-smi → psutil 内存兜底。

    本地采集的意义：``--enable-metrics`` 关闭时服务端什么都不给，但显存/利用率
    照样能亮，看板不会整屏灰。
    """

    name = "gpu"

    def __init__(self, *, allow_subprocess: bool = True) -> None:
        self.allow_subprocess = allow_subprocess
        self._backend: str | None = None
        self._nvml = None
        self._nvml_failed = False

    def fetch(self) -> GpuSnapshot:
        for attempt in (self._from_nvml, self._from_smi):
            snapshot = attempt()
            if snapshot is not None:
                self._sample_host(snapshot)
                return snapshot
        snapshot = self._from_psutil()
        self._sample_host(snapshot)
        return snapshot

    def _sample_host(self, snapshot: GpuSnapshot) -> None:
        """给快照补主机内存 / CPU（psutil），失败只留 ``None``，不拖垮 GPU 数据。"""
        try:
            import psutil

            mem = psutil.virtual_memory()
            snapshot.host_memory_used = mem.used / 1024**2
            snapshot.host_memory_total = mem.total / 1024**2
            # interval=0.1 换一个真实的瞬时忙碌度；interval=None 首次调用恒为 0.0。
            snapshot.cpu_percent = float(psutil.cpu_percent(interval=0.1))
            cores = psutil.cpu_count(logical=True)
            snapshot.cpu_cores = int(cores) if cores else None
        except Exception:  # noqa: BLE001 - psutil 缺失 / 权限受限时主机指标整段缺席
            pass

    # ---- NVIDIA via pynvml ----

    def _from_nvml(self) -> GpuSnapshot | None:
        if self._nvml_failed:
            return None
        try:
            if self._nvml is None:
                import pynvml  # type: ignore[import-not-found]

                pynvml.nvmlInit()
                self._nvml = pynvml
            pynvml = self._nvml
            count = pynvml.nvmlDeviceGetCount()
            devices = []
            for index in range(count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                try:
                    util = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
                except Exception:  # noqa: BLE001 - 部分驱动不支持
                    util = None
                devices.append(
                    {
                        "index": index,
                        "name": pynvml.nvmlDeviceGetName(handle),
                        "memory_used": mem.used / 1024**2,
                        "memory_total": mem.total / 1024**2,
                        "utilization": util,
                        "temperature": _nvml_temperature(pynvml, handle),
                        "power_w": _nvml_power_w(pynvml, handle),
                    }
                )
            self._backend = "pynvml"
            return GpuSnapshot(
                available=True,
                backend="pynvml",
                devices=devices,
                memory_used=sum(d["memory_used"] for d in devices),
                memory_total=sum(d["memory_total"] for d in devices),
            )
        except Exception as exc:  # noqa: BLE001 - 无 GPU / 无驱动都走这条路
            self._nvml_failed = True
            logger.debug("pynvml unavailable: %s", exc)
            return None

    # ---- NVIDIA via nvidia-smi ----

    def _from_smi(self) -> GpuSnapshot | None:
        if not self.allow_subprocess or self._backend == "psutil":
            return None
        if shutil.which("nvidia-smi") is None:
            return None
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,"
            "temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ]
        try:
            proc = subprocess.run(  # noqa: S603 - 固定 argv
                cmd,
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode != 0:
            return None
        devices = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            try:
                devices.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "memory_used": float(parts[2]),
                        "memory_total": float(parts[3]),
                        "utilization": float(parts[4]),
                        # 老驱动 / MIG 会打 [N/A]，缺列也当没有，不要把整块卡丢掉
                        "temperature": _csv_number(parts[5] if len(parts) > 5 else None),
                        "power_w": _csv_number(parts[6] if len(parts) > 6 else None),
                    }
                )
            except ValueError:
                continue
        if not devices:
            return None
        self._backend = "nvidia-smi"
        return GpuSnapshot(
            available=True,
            backend="nvidia-smi",
            devices=devices,
            memory_used=sum(d["memory_used"] for d in devices),
            memory_total=sum(d["memory_total"] for d in devices),
        )

    # ---- 兜底 ----

    def _from_psutil(self) -> GpuSnapshot:
        snapshot = GpuSnapshot(backend="psutil")
        try:
            import psutil

            mem = psutil.virtual_memory()
            snapshot.devices = [
                {
                    "index": 0,
                    "name": "system-memory",
                    "memory_used": mem.used / 1024**2,
                    "memory_total": mem.total / 1024**2,
                    "utilization": None,
                    "temperature": None,
                    "power_w": None,
                }
            ]
            snapshot.memory_used = mem.used / 1024**2
            snapshot.memory_total = mem.total / 1024**2
            snapshot.backend = "psutil"
        except Exception as exc:  # noqa: BLE001
            snapshot.error = str(exc)
        return snapshot


def _nvml_temperature(pynvml: Any, handle: Any) -> float | None:
    """GPU 结温（°C）。没驱动 / 不支持的卡返回 ``None``，不给假的 0。"""
    try:
        getter = getattr(pynvml, "nvmlDeviceGetTemperature", None)
        sensor = getattr(pynvml, "NVML_TEMPERATURE_GPU", 0)
        if getter is None:
            return None
        return float(getter(handle, sensor))
    except Exception:  # noqa: BLE001 - 驱动不支持就算没这个字段
        return None


def _nvml_power_w(pynvml: Any, handle: Any) -> float | None:
    """瞬时功耗（W）。``nvmlDeviceGetPowerUsage`` 给的是毫瓦。"""
    try:
        getter = getattr(pynvml, "nvmlDeviceGetPowerUsage", None)
        if getter is None:
            return None
        milliwatts = float(getter(handle))
    except Exception:  # noqa: BLE001 - MIG / vGPU 常常读不到
        return None
    if milliwatts <= 0:
        return None
    return milliwatts / 1000.0


def _csv_number(raw: str | None) -> float | None:
    """把 ``nvidia-smi`` 的一列转 float，容忍 ``[N/A]`` / ``N/A`` / 空 / 带单位。"""
    if raw is None:
        return None
    text = raw.strip().strip("[]")
    if not text or text.upper() in {"N/A", "NA", "NONE", "[NOT SUPPORTED]", "NOT SUPPORTED"}:
        return None
    match = re.match(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else None


def _totals_only(
    series: Iterable[tuple[dict[str, str], float]] | None,
) -> list[tuple[dict[str, str], float]]:
    """剔除带 ``priority`` 标签的序列，只留总量。

    sglang 的 ``num_running_reqs`` / ``num_queue_reqs`` 是 ``QueueCount``：
    总量写在默认标签上，开 ``--enable-priority-scheduling`` 后每个优先级又多一条
    ``priority="<int>"`` 序列（metrics_collector.py 的 ``_log_gauge_queue_count``）。
    直接全家族求和会把总量和分档重复加起来，数值翻几倍，所以先过一遍。
    """
    return [(labels, value) for labels, value in (series or ()) if not labels.get("priority")]


def _sum_series(series: Iterable[tuple[dict[str, str], float]] | None) -> float:
    return sum(value for _, value in series) if series else 0.0
