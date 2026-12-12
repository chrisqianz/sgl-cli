"""服务端进程包。

``manager`` / ``process`` 走**延迟导出**（PEP 562）。原因是一个真实的循环依赖：
``manager`` 要 import :mod:`sgl_cli.metrics.sources`，而 ``sources`` 又需要
``server.client``。如果包初始化时就在这里拉起 ``manager``，那么从遥测侧
（``import sgl_cli.metrics`` → ``sources`` → ``server.client`` → 本包 → ``manager``
→ ``metrics.sources``）会撞上"部分初始化的模块"而直接
``ImportError: cannot import name 'GpuSource' from partially initialized module``。
把 ``manager`` 挪到首次属性访问时才导入，环就断了。
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from .client import ServerClient, ServerUnavailable
from .logs import LogBuffer, LogEntry, detect_level, parse_line

if TYPE_CHECKING:  # pragma: no cover - 仅类型标注，运行时不导入，避免上面的环
    from .manager import ServerHandle, ServerManager, get_server_manager
    from .process import ServerProcess

# 名称 → 子模块。首次访问时才真正导入。
_LAZY: dict[str, str] = {
    "ServerHandle": "manager",
    "ServerManager": "manager",
    "get_server_manager": "manager",
    "ServerProcess": "process",
}

__all__ = [
    "ServerClient",
    "ServerUnavailable",
    "LogBuffer",
    "LogEntry",
    "detect_level",
    "parse_line",
    "ServerHandle",
    "ServerManager",
    "get_server_manager",
    "ServerProcess",
]


def __getattr__(name: str) -> object:
    """PEP 562 属性钩子：按需导入 manager/process 里的符号。"""
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module_name}", __name__), name)
    globals()[name] = value  # 缓存，后续访问不再走钩子
    return value


def __dir__() -> list[str]:
    return sorted({*globals().keys(), *_LAZY.keys()})
