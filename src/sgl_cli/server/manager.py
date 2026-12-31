"""服务端编排：配置 → argv → 子进程 → 就绪 → 遥测。

这里是整个工具的**唯一写入点**（真正拉起 sglang 的地方），因此把安全性写死：

1. :meth:`ServerManager.dry_run` 先打印 argv —— 用户能在花钱占 GPU 前看清将要执行的命令。
2. ``--enable-metrics`` 未开时先警告再启动，启动后 dashboard 自动走日志兜底（ADR-4）。
3. 端口被占 → :class:`PortInUseError`（附 ``lsof`` 线索）；参数不在 schema 白名单 →
   :class:`UnknownArgumentError`（附最接近的候选）；可执行文件找不到 →
   :class:`SGLangNotFoundError`；起来又挂 → :class:`ServerStartError` 附 stderr 尾部。
4. ``stop()`` 走整个进程组（ADR-5），不留占 GPU 的孤儿。
"""

from __future__ import annotations

import logging
import os
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config.manager import ConfigManager, get_config
from ..errors import (
    PortInUseError,
    ServerStartError,
    SglangNotFoundError,
    SglCliError,
    UnknownArgumentError,
)
from ..i18n import t
from ..metrics.log_parser import parse_line
from ..metrics.session import SessionTracker
from ..metrics.snapshot import PrometheusSample
from ..metrics.sources import GpuSource, LoadSource, LogSource, PrometheusSource
from .client import READY_TIMEOUT, ServerClient
from .logs import LogBuffer, is_access_log
from .process import ServerProcess, build_serve_command

logger = logging.getLogger(__name__)

DEFAULT_READY_TIMEOUT = 180.0

#: 通配监听地址（不能直接拿去探测，见 ``ServerManager.client``）。
_WILDCARD_HOSTS = {"0.0.0.0", "::", "*", ""}

#: 子进程的 ``no_proxy`` 必须覆盖本机回环（见 ``_child_env``）。
_LOOPBACK_NO_PROXY = "127.0.0.1,localhost,::1"


@dataclass
class StartPlan:
    """一次启动的完整计划（dry-run 的展示对象）。"""

    binary: str
    model_path: str
    host: str
    port: int
    arguments: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)
    command: list[str] = field(default_factory=list)
    log_file: str = ""
    metrics_enabled: bool = False
    unknown_arguments: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"binary     : {self.binary}",
            f"model      : {self.model_path}",
            f"endpoint   : http://{self.host}:{self.port}",
            f"log file   : {self.log_file}",
            f"metrics    : {'on' if self.metrics_enabled else 'off (--enable-metrics)'}",
            "command    :",
            "  " + self.command_line(),
        ]
        if self.arguments:
            lines.append("arguments  :")
            for key, value in sorted(self.arguments.items()):
                lines.append(f"  {key} = {value}")
        for warning in self.warnings:
            lines.append(f"! {warning}")
        return "\n".join(lines)

    def command_line(self) -> str:
        """将要执行的完整命令（dry-run 与错误展示用）。"""
        return " ".join(self.command)


class ServerHandle:
    """一次运行的句柄：进程 + 客户端 + 遥测源 + 会话跟踪。"""

    def __init__(
        self,
        *,
        process: ServerProcess,
        client: ServerClient,
        base_url: str,
        model_path: str,
        started_at: float,
        pid_file: Path | None = None,
        metrics_enabled: bool = False,
        warnings: list[str] | None = None,
    ) -> None:
        self.process = process
        self.client = client
        self.base_url = base_url
        self.model_path = model_path
        self.started_at = started_at
        self.pid_file = pid_file
        self.metrics_enabled = metrics_enabled
        # 启动时那些「参数表不认识」之类的提醒得留在句柄上：否则真启动（不是
        # dry-run）时用户一行也看不到，只有 `--dry-run` 才能看到。
        self.warnings = list(warnings or [])

        self.logs = process.logs
        self.load_source = LoadSource(client)
        self.prometheus_source = PrometheusSource(client, enabled_hint=None)
        self.log_source = LogSource(process.logs)
        self.gpu_source = GpuSource()
        self.sessions = SessionTracker()
        self._telemetry_lock = threading.Lock()
        self._last_prometheus: PrometheusSample | None = None

    # ---- 状态 ----

    @property
    def running(self) -> bool:
        return self.process.running

    @property
    def pid(self) -> int | None:
        return self.process.pid

    @property
    def uptime(self) -> float:
        return self.process.uptime or (time.time() - self.started_at)

    def status(self) -> str:
        if not self.process.running:
            return "stopped"
        return "healthy" if self.healthy() else "starting"

    # ---- 遥测 ----

    def poll(self) -> dict[str, Any]:
        """采集一帧；collector 与 CLI status 共用。

        返回 dict 键：``loads`` / ``prometheus`` / ``gpu`` / ``events`` / ``sessions``。
        """
        with self._telemetry_lock:
            loads = self.load_source.fetch()
            prometheus = self.prometheus_source.fetch()
            gpu = self.gpu_source.fetch()
            events = self.log_source.drain()

            # 计数器差分 → 吞吐（累计值直接显示没有意义）
            if not prometheus.is_empty:
                prometheus = self._rates(prometheus)
                self._last_prometheus = prometheus

            # /metrics 关掉时用日志兜底
            if loads.is_empty or loads.degraded:
                estimated = self.log_source.estimate()
                if not estimated.is_empty and (
                    estimated.num_running_reqs is not None or estimated.token_usage is not None
                ):
                    loads = estimated

            self.sessions.update(snapshot=loads, events=events)
            return {
                "loads": loads,
                "prometheus": prometheus,
                "gpu": gpu,
                # 同远端：给窗口而不是本帧增量，否则调度窗口会闪成 idle
                "events": self.log_source.recent_events(),
                "sessions": self.sessions,
            }

    def _rates(self, sample: PrometheusSample) -> PrometheusSample:
        previous = self._last_prometheus
        if previous is None or previous.is_empty:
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
            count = getattr(sample, f"{key}_latency_count")
            total = getattr(sample, f"{key}_latency_sum")
            if count > 0:
                setattr(sample, f"{attr}", total / count)
        return sample

    # ---- 控制 ----

    def healthy(self) -> bool:
        """状态栏用的**廉价**探活：走 ``/ready``，绝不在采集线程里跑生成。

        ``/health`` 在新版 sglang 里会真跑一次 1 token 生成（服务端按秒轮询），
        每秒状态用它 = 每秒往引擎塞一个 health 生成任务，还把采集线程按住一两秒
        —— 看板表现为「越看越卡」。老版本没有 ``/ready`` 时才退回短超时的 ``/health``。
        """
        ready = self.client.ready()
        if ready is not None:
            return ready
        return self.client.health(timeout=READY_TIMEOUT)

    def model_info(self) -> dict[str, Any]:
        return self.client.model_info()

    def flush_cache(self) -> bool:
        return self.client.flush_cache()

    def toggle_metrics(self, *, enable: bool) -> bool:
        return self.client.start_profile() if enable else self.client.stop_profile()

    def stop(self, *, force_after: float = 8.0) -> str:
        result = self.process.stop(force_after=force_after)
        if self.pid_file and self.pid_file.exists():
            try:
                self.pid_file.unlink()
            except OSError:
                pass
        return result


class ServerManager:
    """启动 / 停止 / 查询服务端。"""

    #: ``/ready`` 已经通了、``/health``（会真跑一次生成）迟迟不过时，最多再宽限这些秒数。
    #: 宽限过后按「已启动但健康检查未通过」收口：继续沉默干等三分钟，比一句实话
    #: 更让人以为程序死了。
    HEALTH_GRACE_SECONDS = 30.0
    #: 日志没有新里程碑时，至少每这么多秒说一句在等什么（真机「卡在 startup_complete」
    #: 就是因为老代码只报里程碑、里程碑不动就一直不出声）。
    PROGRESS_INTERVAL = 5.0

    def __init__(self, config: ConfigManager | None = None) -> None:
        self.config = config or get_config()
        self._handle: ServerHandle | None = None
        self._last_plan: StartPlan | None = None
        self._lock = threading.Lock()

    # ---- 查询 ----

    @property
    def handle(self) -> ServerHandle | None:
        handle = self._handle
        if handle is not None and not handle.running:
            self._handle = None
        return self._handle

    @property
    def running(self) -> bool:
        return self.handle is not None

    def client(self, host: str | None = None, port: int | None = None) -> ServerClient:
        defaults = self.config.get_server_defaults()
        target = str(host or defaults["host"])
        if target in _WILDCARD_HOSTS:
            # 通配监听地址不能当客户端目标：连 ``0.0.0.0`` 只是「碰巧能用」，
            # 绑 ``::`` 时干脆连不上 —— 探测一律走回环。
            target = "127.0.0.1"
        return ServerClient(f"http://{target}:{port or defaults['port']}")

    # ---- 计划与校验 ----

    def build_plan(
        self,
        *,
        model_path: str,
        host: str | None = None,
        port: int | None = None,
        arguments: dict[str, Any] | None = None,
        enable_metrics: bool | None = None,
        environment: dict[str, str] | None = None,
        from_profile: Iterable[str] | None = None,
    ) -> StartPlan:
        """组装 :class:`StartPlan` 并做前置校验（**不**启动进程）。

        Args:
            from_profile: 来自配置文件（含 ``sgl import``）的 flag；这些只警告不拦，
                因为本地参数表可能过期，而官方新参数它们根本没见过。

        Raises:
            SGLangNotFoundError / UnknownArgumentError / PortInUseError。
        """
        defaults = self.config.get_server_defaults()
        # 记住调用方（CLI 的 --host/--port）有没有给：给了就是最高优先级，
        # 不能被 profile 里的 --port 抢走。
        caller_host, caller_port = host, port
        host = str(host or defaults.get("host") or "127.0.0.1")
        port = int(port if port is not None else defaults.get("port") or 30000)

        binary = self.config.get_sglang_binary()
        if not binary:
            raise SglangNotFoundError(
                "no sglang binary configured",
                hint="run `sgl system doctor`, or `sgl config set sglang.binary /path/to/sglang`",
            )
        if not shutil.which(binary) and not Path(binary).exists():
            raise SglangNotFoundError(
                f"not usable: {binary}",
                hint="install sglang, run `sgl system doctor` to inspect, "
                "or `sgl config set sglang.binary /path/to/sglang`",
            )

        merged = dict(arguments or {})
        # host/port 必须由我们下发：这里以前只拿它算 base_url 和日志名，sglang
        # 收到的还是它自己的默认 30000 —— ``sgl serve --port 30001`` 就变成了
        # 「在 30001 等一个不在 30001 的服务」，等就绪超时。用户在 profile / --set
        # 里显式写过 --host/--port 时以它为准，并把 plan 的 host/port 拉齐，
        # 否则就绪探针和看板会连到错的地址。位置要在 _unknown_flags 与
        # port_in_use 之前，不然后面的检查用的还是旧值。
        explicit_host = None if caller_host is not None else _explicit_flag(merged, "--host")
        explicit_port = None if caller_port is not None else _explicit_flag(merged, "--port")
        if explicit_host is None:
            merged["--host"] = host
        else:
            host = str(explicit_host)
        if explicit_port is None:
            merged["--port"] = port
        else:
            try:
                port = int(explicit_port)
            except (TypeError, ValueError) as exc:
                raise SglCliError(f"--port must be an integer, got {explicit_port!r}") from exc

        want_metrics = (
            bool(defaults.get("auto_enable_metrics", True))
            if enable_metrics is None
            else enable_metrics
        )
        if want_metrics:
            merged.setdefault("--enable-metrics", True)

        unknown = _unknown_flags(merged)
        unknown_warnings = _gate_unknown_arguments(unknown, from_profile=from_profile)

        use_module = bool(defaults.get("use_launch_module", False))
        command = build_serve_command(binary, model_path, merged, use_launch_module=use_module)
        log_file = self._log_path(port)

        warnings: list[str] = []
        warnings.extend(unknown_warnings)
        if not want_metrics:
            warnings.append(
                "--enable-metrics off: throughput/latency panes fall back to log parsing"
            )
        if self.port_in_use(port, host=host):
            raise PortInUseError(port, owner=self.port_hint(port))

        return StartPlan(
            binary=binary,
            model_path=model_path,
            host=host,
            port=port,
            arguments=merged,
            environment=dict(environment or {}),
            command=command,
            log_file=str(log_file),
            metrics_enabled=want_metrics,
            unknown_arguments=unknown,
            warnings=warnings,
        )

    # ---- 启动 ----

    def start(
        self,
        *,
        model_path: str,
        host: str | None = None,
        port: int | None = None,
        arguments: dict[str, Any] | None = None,
        enable_metrics: bool | None = None,
        environment: dict[str, str] | None = None,
        from_profile: Iterable[str] | None = None,
        ready_timeout: float = DEFAULT_READY_TIMEOUT,
        wait_ready: bool = True,
        on_progress=None,
        dry_run: bool = False,
    ) -> ServerHandle | None:
        """启动服务端。

        Args:
            wait_ready: 阻塞等待 ``/health`` 通过。
            on_progress: `` callable(message: str)`` 进度回调，供 UI 显示等待阶段。
            dry_run: 只校验并返回计划（不落进程）。

        Raises:
            ServerStartError: 进程起来又退出。
            SGLCliError: 已在运行，或前置校验失败。
        """
        with self._lock:
            if self.running:
                raise SglCliError(
                    "a server is already running",
                    hint="`sgl-cli status` to inspect, `sgl-cli stop` before starting another",
                )
            plan = self.build_plan(
                model_path=model_path,
                host=host,
                port=port,
                arguments=arguments,
                enable_metrics=enable_metrics,
                environment=environment,
                from_profile=from_profile,
            )
            if dry_run:
                self._last_plan = plan
                return None

            log_buffer = LogBuffer(maxlen=self._log_maxlen())
            process = ServerProcess(
                plan.command,
                name=f"sglang:{plan.port}",
                log_buffer=log_buffer,
                log_file=Path(plan.log_file),
                env=_child_env(plan.environment),
            )
            try:
                process.start()
            except FileNotFoundError as exc:
                raise SglangNotFoundError(
                    f"cannot exec {plan.binary}", details={"command": plan.command_line()}
                ) from exc

            handle = ServerHandle(
                process=process,
                client=self.client(plan.host, plan.port),
                base_url=f"http://{plan.host}:{plan.port}",
                model_path=model_path,
                started_at=time.time(),
                pid_file=self._pid_path(plan.port),
                metrics_enabled=plan.metrics_enabled,
                warnings=plan.warnings,
            )
            self._write_pid(handle)
            self._handle = handle

            if not wait_ready:
                return handle
            if not self._wait_ready(handle, ready_timeout, on_progress):
                exit_code = process.exit_code
                handle.stop(force_after=3.0)
                self._handle = None
                stderr_tail = "\n".join(process.error_tail[-25:])
                raise ServerStartError(
                    _start_failure_message(exit_code, ready_timeout),
                    stderr_tail=stderr_tail,
                    command=plan.command,
                    details={
                        "exit_code": exit_code,
                        "log_file": plan.log_file,
                        "command": plan.command_line(),
                    },
                    hint=_attribute_start_failure(stderr_tail),
                )
            return handle

    def stop(self, *, port: int | None = None, force_after: float = 8.0) -> str:
        """停止当前托管的服务端。

        Returns:
            ``"graceful"`` / ``"forced"`` / ``"not-running"``。
        """
        with self._lock:
            handle = self._handle
            if handle is None:
                return "not-running"
            result = handle.stop(force_after=force_after)
            self._handle = None
            return result

    def restart(self, **kwargs) -> ServerHandle | None:
        """停止后用同一份参数再起。"""
        handle = self._handle
        model_path = handle.model_path if handle else None
        port = None
        arguments: dict[str, Any] | None = None
        if handle is not None:
            port = _port_of(handle.base_url)
        self.stop()
        if model_path is None:
            raise SglCliError("nothing to restart", hint="pass --model-path")
        return self.start(model_path=model_path, port=port, arguments=arguments, **kwargs)

    # ---- 就绪与健康 ----

    def _wait_ready(self, handle: ServerHandle, timeout: float, on_progress=None) -> bool:
        """等服务端就绪：``/ready`` 当闸门，``/health`` 当确认。

        真机翻过车的写法是「只认 ``/health`` + 1.5 秒超时」：那个端点会**真跑一次
        1 token 生成**（服务端按秒轮询，上限 20 秒），首次生成慢的时候每次都超时，
        于是日志都打到 ``startup_complete`` 了，菜单还干等 ``ready_timeout`` 一句话
        不说 —— 用户看到的就是「卡住」。这里改三条：先问便宜的 ``/ready``；
        ``/health`` 给足预算；没新里程碑也至少每 5 秒说一句在等什么。
        """
        deadline = time.monotonic() + timeout
        started = time.monotonic()
        last_log: str | None = None
        last_wait_at = 0.0
        health_announced = False
        ready_since: float | None = None
        state = t("server.wait_state_starting")
        while time.monotonic() < deadline:
            if not handle.process.is_alive():
                return False
            ready = handle.client.ready()  # 廉价：不跑生成
            if ready is False:
                state = t("server.wait_state_ready")
            else:
                if ready is True and ready_since is None:
                    ready_since = time.monotonic()
                if handle.client.health():
                    return True
                state = t("server.wait_state_health")
                if (
                    ready_since is not None
                    and time.monotonic() - ready_since >= self.HEALTH_GRACE_SECONDS
                ):
                    # 服务自己说能接活、只是那次生成出不来：继续沉默干等更糟，
                    # 收口成「已启动 + 提醒」，把判断交回给人。
                    handle.warnings.append(t("server.health_grace_warning"))
                    logger.warning(
                        "_wait_ready: /ready 已通过但 /health 持续未通过，按已启动收口（不阻塞使用）"
                    )
                    return True
            now = time.monotonic()
            # 三条互斥的播报通道，别再乒乓：
            # 1) 日志出现新行 → 只报这一行（同一行不重复）；
            # 2) /ready 还没通 → 按 PROGRESS_INTERVAL 报「已等 Ns」；
            # 3) /ready 已通但 /health 不过 → 只在进入该状态时报一次。
            #    /health 会真跑生成，首次生成慢时几分钟都不过，每 5 秒刷一条
            #    「/health 未通过（已等 Ns）」只是噪声，用户要的是「别刷屏」。
            message = self._progress_from_logs(handle)
            if message and message != last_log:
                last_log = message
                last_wait_at = now
                if on_progress:
                    on_progress(message)
            elif state == t("server.wait_state_health"):
                if not health_announced:
                    health_announced = True
                    if on_progress:
                        on_progress(
                            t("server.wait_progress", state=state, seconds=int(now - started))
                        )
            elif now - last_wait_at >= self.PROGRESS_INTERVAL:
                last_wait_at = now
                if on_progress:
                    on_progress(t("server.wait_progress", state=state, seconds=int(now - started)))
            time.sleep(1.0)
        return False

    def _progress_from_logs(self, handle: ServerHandle) -> str:
        """从最近日志给一行进度提示（权重加载/CUDA graph 等）。

        跳过 uvicorn 访问日志：每秒一次的 ``GET /ready 503`` 是我们自己的
        轮询造成的，不是引擎状态变化，拿它当进度只会刷屏。
        """
        entries = [e for e in handle.logs.tail(8) if not is_access_log(e.raw)]
        for entry in reversed(entries):
            event = entry.event or parse_line(entry.raw)
            if event and event.get("kind") == "milestone":
                return str(event.get("name") or "")
        return entries[-1].text()[:80] if entries else ""

    # ---- 路径 ----

    def _log_path(self, port: int) -> Path:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        return self.config.logs_dir / f"sglang-{port}-{stamp}.log"

    def _pid_path(self, port: int) -> Path:
        return self.config.logs_dir.parent / f"server-{port}.pid"

    def _log_maxlen(self) -> int:
        prefs = self.config.get_ui_preferences() or {}
        return int(prefs.get("dashboard", {}).get("log_maxlen", 2000))

    def _write_pid(self, handle: ServerHandle) -> None:
        if handle.pid is None or handle.pid_file is None:
            return
        try:
            handle.pid_file.parent.mkdir(parents=True, exist_ok=True)
            handle.pid_file.write_text(str(handle.pid), encoding="utf-8")
        except OSError as exc:
            logger.warning("cannot write pid file: %s", exc)

    # ---- 端口 ----

    @staticmethod
    def port_in_use(port: int, *, host: str = "127.0.0.1", timeout: float = 0.4) -> bool:
        """TCP 连接探测：连得上说明有东西在听。"""
        if port <= 0 or port > 65535:
            raise ValueError(f"invalid port: {port}")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            return sock.connect_ex((host, port)) == 0

    @staticmethod
    def port_hint(port: int) -> str:
        """尽力给出占用者（``lsof`` 不在就返回通用提示）。"""
        if shutil.which("lsof") is None:
            return f"something is already listening on :{port}"
        try:
            proc = subprocess.run(  # noqa: S603 - 固定 argv
                ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return f"something is already listening on :{port}"
        lines = [ln for ln in proc.stdout.splitlines()[1:] if ln.strip()]
        if not lines:
            return f"something is already listening on :{port}"
        first = lines[0].split()
        return f"{first[0]} (pid {first[1]}) is holding :{port}"


# ---- 模块级辅助 ----


#: 启动失败的归因表：stderr 里的指纹 → 一句指得动下一步的话。
#: 没有这张表时用户只能读到 sglang 转印的通用报错 —— 真机现场：day-0 模型的
#: ``Transformers does not recognize this architecture`` 让用户跑去怀疑自己装错
#: 了 transformers（其实 sglang 锁死了版本，缺的是 sglang 对模型的支持）。
_FAILURE_ATTRIBUTIONS: tuple[tuple[str, str], ...] = (
    (
        "does not recognize this architecture",
        "model is newer than this sglang build: check the model's official cookbook "
        "for the sglang version it pins and upgrade sglang; sglang pins transformers, "
        "so do NOT 'pip install --upgrade transformers' on its own",
    ),
    (
        "out of memory",
        "out of memory: if another process holds the GPU (the log line above may name "
        "its PID — check `nvidia-smi`), free the card first; otherwise lower "
        "--mem-fraction-static, cap --max-running-requests, or (MoE) accept the "
        "recommended expert-paging optional flags",
    ),
)


def _attribute_start_failure(stderr_tail: str) -> str | None:
    lowered = stderr_tail.lower()
    for needle, hint in _FAILURE_ATTRIBUTIONS:
        if needle in lowered:
            return hint
    return None


def _start_failure_message(exit_code: int | None, ready_timeout: float) -> str:
    """进程还活着就别报「exited」—— 真机打出过 ``exit=None``：让用户等一个不存在的退出码。

    负数是信号致死。真机两种都见过：worker 崩了之后 sglang 自己的 watchdog 调
    ``kill_process_tree``（日志里那句 ``Received sigquit``），以及整机内存吃紧时内核
    出手。别把「被信号杀的」写成体面的 exited —— 用户值得知道死法。
    """
    if exit_code is None:
        return f"sglang did not become ready within {int(ready_timeout)}s (still running)"
    if exit_code < 0:
        return (
            f"sglang was killed by signal {-exit_code} before becoming ready "
            "(read the log lines above: sglang's own watchdog kills the tree after a "
            "worker crash; the kernel does the same under host-RAM pressure)"
        )
    return f"sglang exited before becoming ready (exit={exit_code})"


def _explicit_flag(arguments: dict[str, Any], flag: str) -> Any:
    """用户是否在 profile / --set 里显式给过这个 flag（给过就别替他决定）。

    键不止一种形态：``--host`` 是归一后的写法，``host`` / ``host_port``
    这种不带 -- 的可能来自手写的 profiles.json，都得认。
    """
    bare = flag.lstrip("-")
    for key in (flag, bare, bare.replace("-", "_")):
        if key in arguments:
            return arguments[key]
    return None


def _child_env(environment: Mapping[str, Any] | None) -> dict[str, str] | None:
    """档位里的环境变量 → 子进程 env。

    必须是 ``os.environ`` 的**叠加**而不是替换：``Popen(env=…)`` 会整份替掉环境，
    直接传用户那几个 ``SGLANG_*`` 会把 ``PATH`` / ``HOME`` / ``CUDA_VISIBLE_DEVICES``
    一并弄没，服务根本起不来。

    另外**永远**给 ``no_proxy`` 补上回环地址。这不是洁癖：sglang 起完 HTTP 后会自己
    用 ``requests`` 回打 ``127.0.0.1:<port>/model_info`` 做 warmup，成功后才会把
    ``server_status`` 置成 ``Up``。开发机为了拉 GitHub 常导出 ``http_proxy``，子进程
    一继承，这次回打就被送到外网代理上 —— 代理访问不了本机端口，于是 warmup 重试
    两分钟、``/ready`` 与 ``/health`` 一直 503（但真实生成其实能用），最后进程自己
    ``kill_process_tree``。真机就是这么「卡在 startup_complete」的。

    只收 ``Mapping[str, Any]``：手改的 JSON 里 ``--paged-experts-host-memory-gb: 45``
    这类数字值也得能下发，因此统一转字符串。
    """
    env = {**os.environ, **{str(k): str(v) for k, v in (environment or {}).items()}}
    for key in ("no_proxy", "NO_PROXY"):
        current = env.get(key, "").strip()
        merged = f"{current},{_LOOPBACK_NO_PROXY}" if current else _LOOPBACK_NO_PROXY
        env[key] = merged
    return env


# 内置参数表只有几十条，拿它拦人会把官方新参数全部误伤；同步过的表才有这个自信。
_MIN_TRUSTED_KEYS = 200


def _schema_is_trusted() -> bool:
    """本地参数表能不能拿来拦人 —— 要同时满足「同步过」和「够全」。

    光是 ``source`` 里带 ``sync`` 不算：项目内置那份兜底表本身就是从 sglang
    同步出来的快照，只有 45 条，拿它拦人的后果和没有表一样 —— 官方新参数
    全被当成拼写错误。只有跟真 sglang 同步过的大表才有资格拒绝启动。
    """
    from ..config.schemas import get_schema_manager

    try:
        schema = get_schema_manager()
        keys = len(schema.list_all_arguments())
        synced = "sync" in str(schema.source or "").lower()
        return synced and keys >= _MIN_TRUSTED_KEYS
    except Exception:  # noqa: BLE001 - 表读不出来就当不可信，别拦启动
        return False


def _gate_unknown_arguments(unknown: list[str], *, from_profile: Iterable[str] | None) -> list[str]:
    """参数表是用来**提醒**的，不是用来拦路的 —— sglang 自己才是权威。

    官方文档里的 ``--enable-paged-experts`` 这类新参数，内置表（几十条）根本不认识；
    要是直接拒绝启动，``sgl import`` 导进来的官方 MoE 配置就一个也跑不起来。
    所以：来自配置文件的只警告；只有用户这次手敲的 ``--set`` / 透传参数，
    且本地表确实同步过，才直接拦下 —— 那是拼写错误高发的地方。

    拦与提醒都带上「你是不是想写 ``--tp-size``」：只说「不认识」等于把
    argparse 的报错往前搬了一遍，用户还是得自己去翻文档。
    """
    if not unknown:
        return []
    from ..config.schemas import normalize_flag

    soft = {normalize_flag(str(flag)) for flag in (from_profile or ())}
    blocking = [flag for flag in unknown if normalize_flag(str(flag)) not in soft]
    suggestions = _suggest_flags(unknown)
    if blocking and _schema_is_trusted():
        raise UnknownArgumentError(
            blocking,
            suggestions={flag: suggestions[flag] for flag in blocking if suggestions.get(flag)},
        )
    listed = ", ".join(unknown[:4]) + (" …" if len(unknown) > 4 else "")
    warnings = [
        f"{len(unknown)} argument(s) not in the local sglang argument table ({listed}); "
        "run `sgl schema sync` to refresh it"
    ]
    warnings += [f"{flag} → did you mean {guess}?" for flag, guess in suggestions.items() if guess]
    return warnings


def _suggest_flags(unknown: list[str]) -> dict[str, str]:
    """给每个未知参数找一个最像的已知参数（给不出可信候选就不进字典）。"""
    from ..config.schemas import get_schema_manager, normalize_flag

    try:
        schema = get_schema_manager()
    except Exception:  # noqa: BLE001 - 提示功能，表读不出来就安静
        return {}
    found: dict[str, str] = {}
    for flag in unknown:
        name = str(flag)
        try:
            guess = schema.suggest_flag(name)
        except Exception:  # noqa: BLE001
            continue
        if guess and guess != normalize_flag(name):
            found[name] = guess
    return found


def _unknown_flags(arguments: dict[str, Any]) -> list[str]:
    from ..config.schemas import get_schema_manager

    try:
        return get_schema_manager().unknown_arguments(dict(arguments))
    except Exception as exc:  # noqa: BLE001 - schema 坏掉时不阻塞启动
        logger.debug("schema unavailable: %s", exc)
        return []


def _port_of(base_url: str) -> int | None:
    try:
        return int(base_url.rsplit(":", 1)[1])
    except (ValueError, IndexError):
        return None


_manager: ServerManager | None = None


def get_server_manager() -> ServerManager:
    """进程内单例，但**跟着当前活动配置目录走**。

    以前只判 ``is None``：第一个带 ``--config-dir`` 的调用把 manager 钉死，
    同一进程里后来的调用继续用第一份配置 —— 菜单与看板就在一个进程里跑命令，
    测试更是每个用例换一个目录，表现为「binary 明明配了，却说不存在」。
    服务在跑时不换，不然 handle 丢了就成一团没人管的进程。
    """
    global _manager
    config = get_config()
    if _manager is not None and _manager.config.config_dir != config.config_dir:
        if _manager.handle is None:
            _manager = None
    if _manager is None:
        _manager = ServerManager(config)
    return _manager


def reset_server_manager() -> None:
    global _manager
    _manager = None
