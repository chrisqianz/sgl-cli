"""单键输入：看板的键盘操控（不经过 inquirer）。

rich 的 ``Live`` 只负责渲染，键盘要自己读。用 ``termios``+``tty`` 进 raw mode，
``select`` 带超时轮询 —— 无输入时不烧 CPU，也不阻塞刷新线程。
Windows 回退 ``msvcrt``；非 TTY（管道/CI）直接返回 ``None``，让看板能
``--once`` 渲染一帧就退出。
"""

from __future__ import annotations

import logging
import os
import select
import sys
from contextlib import contextmanager
from typing import Iterator

logger = logging.getLogger(__name__)

# 平台相关模块在函数内部延迟导入，避免模块级条件导入把类型检查器绕晕。
try:  # POSIX
    import termios as _termios
    import tty as _tty

    _HAS_TERMIOS = True
except ImportError:  # pragma: no cover - Windows
    _termios = None  # type: ignore[assignment]
    _tty = None  # type: ignore[assignment]
    _HAS_TERMIOS = False

try:  # Windows
    import msvcrt as _msvcrt

    _HAS_MSVCRT = True
except ImportError:
    _msvcrt = None  # type: ignore[assignment]
    _HAS_MSVCRT = False


# 方向键 / 功能键的 CSI 序列 → 逻辑键名
_CSI_KEYS = {
    b"[A": "up",
    b"[B": "down",
    b"[C": "right",
    b"[D": "left",
    b"[H": "home",
    b"[F": "end",
    b"[5~": "pgup",
    b"[6~": "pgdn",
    b"[Z": "shift_tab",
}


class KeyReader:
    """非阻塞单键读取器。

    :meth:`read` 返回逻辑键名（``up/down/left/right/pgup/pgdn/home/end/shift_tab``）、
    单个可打印字符、``ctrl_c``，或 ``None``（超时无输入）。
    """

    def __init__(self, stream=None) -> None:
        self.stream = stream or sys.stdin
        self._fd: int | None = None
        self._saved = None
        self._raw_on = False
        self._buffer = bytearray()

    @property
    def interactive(self) -> bool:
        """stdin 是否为可交互 TTY。CI / 管道下为 False，看板应只渲染一帧。"""
        try:
            return bool(self.stream.isatty())
        except Exception:  # noqa: BLE001
            return False

    def __enter__(self) -> KeyReader:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def start(self) -> None:
        if not self.interactive or self._raw_on:
            return
        if _HAS_TERMIOS and _termios is not None and _tty is not None:
            try:
                fd: int = self.stream.fileno()
                self._saved = _termios.tcgetattr(fd)
                self._fd = fd
                _tty.setcbreak(fd)
                self._raw_on = True
            except Exception as exc:  # noqa: BLE001 - 拿不到 tty 就退化为无键盘
                logger.debug("raw mode unavailable: %s", exc)
                self._raw_on = False
        elif _HAS_MSVCRT:  # pragma: no cover - Windows
            self._raw_on = True

    def stop(self) -> None:
        if (
            self._raw_on
            and _HAS_TERMIOS
            and _termios is not None
            and self._saved is not None
            and self._fd is not None
        ):
            try:
                _termios.tcsetattr(self._fd, _termios.TCSADRAIN, self._saved)
            except Exception as exc:  # noqa: BLE001
                logger.debug("restore tty failed: %s", exc)
        self._raw_on = False
        self._buffer.clear()

    def read(self, timeout: float = 0.05) -> str | None:
        """读一个逻辑键，最多等 ``timeout`` 秒。"""
        if not self._raw_on:
            return self._read_fallback(timeout)
        if _HAS_MSVCRT and not _HAS_TERMIOS:  # pragma: no cover - Windows
            return self._read_windows(timeout)
        return self._read_posix(timeout)

    # ---- 内部 ----

    def _read_posix(self, timeout: float) -> str | None:
        assert self._fd is not None
        try:
            ready, _, _ = select.select([self._fd], [], [], timeout)
        except (OSError, ValueError):
            return None
        if not ready:
            return None
        try:
            chunk = os.read(self._fd, 8)
        except OSError:
            return None
        if not chunk:
            return None

        self._buffer.extend(chunk)
        # ESC 开头的转义序列可能分多次到达：先尝试整段匹配，不匹配则等下一轮
        if self._buffer.startswith(b"\x1b"):
            seq = bytes(self._buffer[1:])
            if seq in _CSI_KEYS:
                self._buffer.clear()
                return _CSI_KEYS[seq]
            if seq in (b"[", b"", b"O"):
                return None  # 半截转义，等后续字节
            self._buffer.clear()
            return "esc"
        self._buffer.clear()
        return _decode_byte(chunk)

    def _read_windows(self, timeout: float) -> str | None:  # pragma: no cover - Windows
        import time

        if _msvcrt is None:  # pragma: no cover
            return None
        # Windows 只有 ``getwch`` 是保证有的；``kbhit`` 在部分平台/stub 里缺失，
        # 取不到就呰 POSIX 回退路径，而不是 AttributeError 炸掉键盘。
        kbhit = getattr(_msvcrt, "kbhit", None)
        getwch = getattr(_msvcrt, "getwch", None)
        if kbhit is None or getwch is None:  # pragma: no cover
            return None
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if kbhit():
                chunk = getwch()
                if chunk in ("\x00", "\xe0"):
                    chunk = getwch()
                    return {"H": "up", "P": "down", "K": "left", "M": "right"}.get(chunk)
                return _decode_byte(chunk.encode("utf-8", "ignore"))
            time.sleep(0.01)
        return None

    def _read_fallback(self, timeout: float) -> str | None:
        """非 TTY：不读键。给 timeout 睡眠以便调用方节奏稳定。"""
        if timeout > 0:
            try:
                ready, _, _ = select.select([self.stream], [], [], timeout)
            except (OSError, ValueError):
                return None
            if not ready:
                return None
            line = self.stream.readline()
            if not line:
                return "q"
            return line.strip()[:1] or None
        return None


def _decode_byte(chunk: bytes) -> str | None:
    if not chunk:
        return None
    if chunk == b"\x03":
        return "ctrl_c"
    if chunk in (b"\r", b"\n"):
        return "enter"
    if chunk == b"\t":
        return "tab"
    if chunk == b"\x7f":
        return "backspace"
    if chunk == b"\x1b":
        return "esc"
    if chunk == b" ":
        return "space"
    try:
        text = chunk.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return text or None


@contextmanager
def raw_input_mode(stream=None) -> Iterator[KeyReader]:
    """``with raw_input_mode() as keys:`` 的糖。"""
    reader = KeyReader(stream)
    reader.start()
    try:
        yield reader
    finally:
        reader.stop()
