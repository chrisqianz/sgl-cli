"""子命令分发表。

``parser`` 只给每个子命令塞了一个字符串 ``func``，这里查表调用真正的 ``cmd_*``。
好处：命令行解析和实现完全解耦，菜单也能直接借用同一批函数。
"""

from __future__ import annotations

import argparse
from typing import Callable

from .config_cmds import cmd_config, cmd_model, cmd_profile, cmd_schema
from .import_cmds import cmd_import
from .menu import cmd_menu
from .server_cmds import cmd_dashboard, cmd_list, cmd_logs, cmd_serve, cmd_stop
from .system_cmds import cmd_lang, cmd_system

DISPATCH: dict[str, Callable[[argparse.Namespace], int]] = {
    "serve": cmd_serve,
    "stop": cmd_stop,
    "list": cmd_list,
    "status": cmd_list,  # ``sgl status`` 是 ``sgl list`` 的别名
    "dashboard": cmd_dashboard,
    "logs": cmd_logs,
    "config": cmd_config,
    "profile": cmd_profile,
    "import": cmd_import,
    "model": cmd_model,
    "schema": cmd_schema,
    "system": cmd_system,
    "lang": cmd_lang,
    "menu": cmd_menu,
}


def dispatch(command: str, args: argparse.Namespace) -> int:
    """执行一个子命令，返回退出码。"""
    handler = DISPATCH.get(command)
    if handler is None:
        from ...i18n import t
        from ..output import fail

        fail(t("cli.unknown_command", command=command))
        return 2
    return handler(args)


__all__ = ["DISPATCH", "dispatch"]
