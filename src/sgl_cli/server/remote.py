"""连"别人起的服务端"时的句柄。

看板不该只服务 sgl-cli 自己起的进程 —— 生产环境里服务端多半由 systemd/k8s 管着。
:class:`RemoteServerHandle` 与 :class:`~sgl_cli.server.manager.ServerHandle` 同形状
（同样的 ``poll()`` 帧、同样的 ``sessions`` 跟踪），但**没有进程可管**，
因此 ``stop()`` 明确拒绝，避免误杀不属于本工具的进程。
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from ..errors import SglCliError
from ..metrics.session import SessionTracker
from ..metrics.sources import GpuSource, LoadSource, LogSource, PrometheusSource
from .client import READY_TIMEOUT, ServerClient
from .logs import LogBuffer

# 健康探测节流：看板每秒一帧，别把 /health 打成-DDoS
_HEALTH_TTL = 2.0

logger = logging.getLogger(__name__)


class RemoteServerHandle:
    """只读句柄：能看，不能停。"""

    def __init__(
        self,
        *,
        base_url: str,
        client: ServerClient | None = None,
        model_path: str = "<remote>",
        metrics_enabled: bool | None = None,
        log_file: str | Path | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.client = client or ServerClient(self.base_url)
        self.model_path = model_path
        self.started_at = time.time()
        self.metrics_enabled = metrics_enabled
        self.pid_file: Path | None = None

        # 服务端由别人起的时候，引擎日得不在我们手里：SGLang **没有** /logs 接口
        # （http_server.py 里只有 /health /health_generate /server_info /metrics 这类），
        # 只能让用户把日得文件路径交出来 —— 同机部署或挂了共享卷时可行。
        self.log_file = Path(log_file).expanduser() if log_file else None
        self.log_error: str | None = None
        self._log_offset = 0

        self.logs = LogBuffer(maxlen=2000)
        self.load_source = LoadSource(self.client)
        self.prometheus_source = PrometheusSource(self.client, enabled_hint=metrics_enabled)
        self.log_source = LogSource(self.logs)
        self.gpu_source = GpuSource()
        self.sessions = SessionTracker()

        self._last_prometheus: Any = None
        self._health: tuple[float, bool] | None = None

    # ---- 状态 ----

    @property
    def running(self) -> bool:
        return self.healthy()

    @property
    def pid(self) -> int | None:
        return None

    @property
    def uptime(self) -> float:
        return time.time() - self.started_at

    def status(self) -> str:
        return "healthy" if self.healthy() else "unreachable"

    def healthy(self) -> bool:
        now = time.time()
        if self._health and now - self._health[0] < _HEALTH_TTL:
            return self._health[1]
        # /ready 不跑生成：远端看板每秒刷新，用 /health 等于每秒往人家引擎塞一次生成。
        ready = self.client.ready()
        ok = ready if ready is not None else self.client.health(timeout=READY_TIMEOUT)
        self._health = (now, ok)
        return ok

    # ---- 遥测（与 ServerHandle.poll() 同形状）----

    def poll(self) -> dict[str, Any]:
        loads = self.load_source.fetch()
        prometheus = self.prometheus_source.fetch()
        gpu = self.gpu_source.fetch()
        self._pump_log_file()
        events = self.log_source.drain()

        if prometheus is not None and not prometheus.is_empty:
            prometheus = self._rates(prometheus)
            self._last_prometheus = prometheus

        self.sessions.update(snapshot=loads, events=events)
        return {
            "loads": loads,
            "prometheus": prometheus,
            "gpu": gpu,
            # 交给看板的是窗口（跳帧累积），不是本帧增量：否则调度窗口会闪成 idle
            "events": self.log_source.recent_events(),
            "sessions": self.sessions,
        }

    def _pump_log_file(self) -> None:
        """增量尾读引擎日得文件（远端模式下唯一的日得来源）。

        只做 ``stat`` + ``seek``：只读偏移量之后的新字节；文件变短说明被轮转/截断，
        就从头再来。任何 IO 错误只记下来让日得窗口去解释，不能让整帧遥测挂掉。
        """
        path = self.log_file
        if path is None:
            return
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                if path.stat().st_size < self._log_offset:  # 轮转 / 截断
                    self._log_offset = 0
                fh.seek(self._log_offset)
                fresh = fh.readlines()
                self._log_offset = fh.tell()
        except OSError as exc:
            self.log_error = f"{path}: {exc}"
            logger.debug("cannot tail %s: %s", path, exc)
            return
        self.log_error = None
        lines = [line.rstrip("\n") for line in fresh if line.strip()]
        if lines:
            self.logs.extend(lines)

    def _rates(self, sample: Any) -> Any:
        """计数器差分 → 吞吐。与 ``ServerHandle._rates`` 同逻辑，两处刻意不共享基类：
        一个跟进程走，一个不跟，硬抽公共层会让两边互相牵制。
        """
        previous = self._last_prometheus
        if previous is None or getattr(previous, "is_empty", True):
            return sample
        dt = max(sample.timestamp - previous.timestamp, 1e-6)
        for metric, key in (
            ("sglang:prompt_tokens_total", "prompt_throughput"),
            ("sglang:generation_tokens_total", "generation_throughput"),
            ("sglang:num_requests_total", "request_throughput"),
        ):
            now = sample.counters.get(metric)
            before = previous.counters.get(metric)
            if now is not None and before is not None and now >= before:
                setattr(sample, key, (now - before) / dt)
        for key, attr in (
            ("prompt", "prompt_latency_avg"),
            ("e2e", "e2e_latency_avg"),
            ("queue", "queue_latency_avg"),
        ):
            count = getattr(sample, f"{key}_latency_count", 0)
            total = getattr(sample, f"{key}_latency_sum", 0.0)
            if count > 0:
                setattr(sample, attr, total / count)
        return sample

    # ---- 控制 ----

    def model_info(self) -> dict[str, Any]:
        return self.client.model_info()

    def flush_cache(self) -> bool:
        return self.client.flush_cache()

    def toggle_metrics(self, *, enable: bool) -> bool:
        # 外部服务端默认不动它的 metrics 开关，交给用户显式操作
        raise SglCliError(
            "refusing to toggle metrics on a server sgl-cli did not start",
            hint="start it with `sgl serve` if you want sgl-cli to manage it",
        )

    def stop(self, *, force_after: float = 8.0) -> str:  # noqa: ARG002
        """明确拒绝：这个进程不归本工具管。"""
        raise SglCliError(
            f"refusing to stop {self.base_url}: it was not started by sgl-cli",
            hint="stop it with your service manager, or `sgl stop <port> --force` if you are sure",
            exit_code=1,
        )
