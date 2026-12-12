"""托管 ``sglang serve`` 子进程。

要点：
- ``start_new_session=True`` 起独立进程组 —— SGLang 会 fork 出 scheduler / detokenizer
  等子进程，只 kill 父进程会留下占着 GPU 的孤儿（ADR-5）。
- stdout/stderr 合并进一个读取线程，同时喂 :class:`LogBuffer`（看板）与日志文件
  （排障）。读取线程只做行级 IO，不做 HTTP。
- 记住最近 N 行 ``[error]`` 输出，供 :class:`~sgl_cli.errors.ServerStartError` 附带上下文。
"""

from __future__ import annotations

import collections
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Sequence

from .logs import LogBuffer, parse_line

logger = logging.getLogger(__name__)

ERROR_TAIL_SIZE = 40
STOP_GRACE_SECONDS = 8.0
KILL_GRACE_SECONDS = 5.0


class ServerProcess:
    """一个 ``sglang serve`` 子进程的生命周期。

    Args:
        command: 完整 argv（含可执行文件）。
        log_buffer: 看板消费的缓冲；``None`` 时内部自建（便于单测）。
        log_file: 落盘路径；``None`` 时不落盘。
        cwd / env: 透传给 :class:`subprocess.Popen`。
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        name: str = "sglang",
        log_buffer: LogBuffer | None = None,
        log_file: Path | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.command: list[str] = [str(c) for c in command]
        self.name = name
        self.logs = log_buffer or LogBuffer()
        self.log_file = log_file
        self.cwd = cwd
        self.env = env

        self._proc: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None
        self._writer_lock = threading.Lock()
        self._log_handle = None
        self._error_tail: deque[str] = collections.deque(maxlen=ERROR_TAIL_SIZE)
        self._started_at: float | None = None
        self._stopped_at: float | None = None
        self._exit_code: int | None = None
        self._state = "idle"  # idle | starting | running | stopping | stopped | crashed
        self._state_lock = threading.Lock()

    # ---- 属性 ----

    @property
    def state(self) -> str:
        with self._state_lock:
            return self._state

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc else None

    @property
    def exit_code(self) -> int | None:
        # ``_exit_code`` 只在 _finalize 里落一次；进程崩溃后 manager 就来读会拿到
        # None，于是打出「exited (exit=None)」这种自相矛盾的话（真机现场）。
        # 属性本身就该给真值：poll() 对活进程无副作用，顺手收编。
        if self._exit_code is None and self._proc is not None:
            self._exit_code = self._proc.poll()
        return self._exit_code

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def uptime(self) -> float | None:
        if self._started_at is None:
            return None
        end = self._stopped_at if self._stopped_at is not None else time.time()
        return max(0.0, end - self._started_at)

    @property
    def error_tail(self) -> list[str]:
        return list(self._error_tail)

    def command_line(self) -> str:
        return " ".join(self.command)

    # ---- 生命周期 ----

    def start(self) -> None:
        """启动子进程并挂上读取线程。

        Raises:
            FileNotFoundError: 可执行文件不存在。
            RuntimeError: 已在运行。
        """
        if self.running:
            raise RuntimeError(f"{self.name} already running (pid={self.pid})")

        env = dict(os.environ)
        if self.env:
            env.update(self.env)
        # 不缓冲：否则看板要等满 4KB 才看到日志，启动阶段看起来"卡住"
        env.setdefault("PYTHONUNBUFFERED", "1")

        if self.log_file is not None:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            self._log_handle = self.log_file.open("a", encoding="utf-8", buffering=1)

        self._set_state("starting")
        self.logs.append_raw(f"[sgl-cli] exec: {self.command_line()}", source="system")
        try:
            self._proc = subprocess.Popen(  # noqa: S603 - argv 由我们构造，不经 shell
                self.command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=self.cwd,
                env=env,
                start_new_session=True,  # 独立进程组，便于整组 kill
            )
        except FileNotFoundError:
            self._set_state("stopped")
            self._close_log()
            raise
        except OSError as exc:
            self._set_state("crashed")
            self._close_log()
            raise RuntimeError(f"failed to launch {self.name}: {exc}") from exc

        self._started_at = time.time()
        self._stopped_at = None
        self._exit_code = None
        self._set_state("running")

        self._reader = threading.Thread(
            target=self._pump, args=(self._proc,), name=f"{self.name}-stdout", daemon=True
        )
        self._reader.start()

    def stop(self, *, force_after: float = STOP_GRACE_SECONDS) -> str:
        """优雅停止：SIGINT → SIGTERM → SIGKILL（整个进程组）。

        Returns:
            ``"graceful"`` / ``"forced"`` / ``"not-running"``。
        """
        proc = self._proc
        if proc is None or proc.poll() is not None:
            self._finalize()
            return "not-running"

        self._set_state("stopping")
        self._signal_group(signal.SIGINT)
        if self._wait_exit(force_after):
            self._finalize()
            return "graceful"

        self._signal_group(signal.SIGTERM)
        if self._wait_exit(3.0):
            self._finalize()
            return "graceful"

        self._signal_group(signal.SIGKILL)
        self._wait_exit(KILL_GRACE_SECONDS)
        self._finalize()
        return "forced"

    def wait(self, timeout: float | None = None) -> int | None:
        """等待进程退出（用于 CLI ``serve --foreground``）。"""
        if self._proc is None:
            return None
        try:
            code = self._proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
        self._finalize()
        return code

    def is_alive(self) -> bool:
        """供就绪轮询使用：进程还活着（未启动也算活着，交给 health 判定）。"""
        if self._proc is None:
            return True
        return self._proc.poll() is None

    # ---- 内部 ----

    def _pump(self, proc: subprocess.Popen) -> None:
        """读取线程：逐行喂缓冲 + 落盘，错误行进 error_tail。"""
        stream = proc.stdout
        if stream is None:
            return
        parser = _lazy_event_parser()
        try:
            for line in stream:
                if not line.strip():
                    continue
                entry = parse_line(line.rstrip("\r\n"))
                event = parser(entry.raw) if parser else None
                if event:
                    entry.event = event
                self.logs.append(entry)
                self._persist(entry)
                if entry.level == "error":
                    self._error_tail.append(entry.raw[:400])
        except Exception as exc:  # noqa: BLE001 - 读取线程不得冒泡
            logger.debug("stdout pump ended: %s", exc)
        finally:
            try:
                stream.close()
            except OSError:
                pass
            self._finalize()

    def _persist(self, entry) -> None:
        handle = self._log_handle
        if handle is None:
            return
        with self._writer_lock:
            try:
                handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{entry.source}] {entry.raw}\n")
            except OSError as exc:  # 磁盘满等：丢日志不影响服务
                logger.warning("log write failed: %s", exc)

    def _signal_group(self, sig: int) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), sig)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            if sig == signal.SIGKILL:
                proc.kill()
            else:
                proc.send_signal(sig)
        except (ProcessLookupError, OSError):
            pass

    def _wait_exit(self, timeout: float) -> bool:
        proc = self._proc
        if proc is None:
            return True
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return True
            time.sleep(0.1)
        return False

    def _finalize(self) -> None:
        proc = self._proc
        if proc is not None and proc.poll() is not None and self._exit_code is None:
            self._exit_code = proc.returncode
        if self._stopped_at is None and proc is not None and proc.poll() is not None:
            self._stopped_at = time.time()
            crashed = self._exit_code not in (0, None) and self.state != "stopping"
            self._set_state("crashed" if crashed else "stopped")
            self.logs.append_raw(f"[sgl-cli] exited code={self._exit_code}", source="system")
        self._close_log()

    def _close_log(self) -> None:
        with self._writer_lock:
            if self._log_handle is not None:
                try:
                    self._log_handle.close()
                except OSError:
                    pass
                self._log_handle = None

    def _set_state(self, state: str) -> None:
        with self._state_lock:
            self._state = state

    # ---- 上下文管理 ----

    def __enter__(self) -> ServerProcess:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


def _lazy_event_parser():
    """延迟导入日志解析器，避免 server ←→ metrics 循环依赖。"""
    try:
        from ..metrics.log_parser import parse_batch_line
    except Exception:  # noqa: BLE001 - 解析器缺失只影响事件富化
        return None
    return parse_batch_line


def interpreter_for_binary(binary: str) -> str:
    """给定 sglang 可执行文件路径，返回**同环境**的 python 解释器。

    ``python -m sglang.launch_server`` 必须用 sglang 自己那个环境的解释器，
    用 :data:`sys.executable` 会拿到 sgl-cli 自己的 venv —— sglang 装在另一个
    （常见：因为 1.0.0 要 Python ≥ 3.11 而 sgl-cli 跑在 3.10）环境里时，
    拉起来的子进程直接 ``ModuleNotFoundError: sglang``。

    Args:
        binary: 配置的 ``sglang`` 可执行文件（可以是绝对路径或 PATH 上的名字）。

    Returns:
        解释器路径；推不出来时回退到当前解释器。
    """
    path = Path(binary).expanduser()
    if not path.is_absolute():
        from shutil import which

        found = which(binary)
        if not found:
            return sys.executable
        path = Path(found)
    for name in ("python", "python3"):
        candidate = path.parent / name
        if candidate.exists():
            return str(candidate)
    return sys.executable


def build_serve_command(
    binary: str,
    model_path: str,
    arguments: dict[str, Any] | None = None,
    *,
    use_launch_module: bool = False,
) -> list[str]:
    """组装 argv。

    Args:
        binary: ``sglang`` 可执行文件路径。
        use_launch_module: True 时用 ``python -m sglang.launch_server``
            （旧发布形态；SGLang 会打 deprecation warning）。
    """
    if use_launch_module:
        cmd = [
            interpreter_for_binary(binary),
            "-m",
            "sglang.launch_server",
            "--model-path",
            model_path,
        ]
    else:
        cmd = [binary, "serve", "--model-path", model_path]
    if arguments:
        from ..config.schemas import get_schema_manager

        cmd.extend(get_schema_manager().build_cli_args(arguments))
    return cmd
