"""``sgl`` 入口。

职责只有四件：解析全局参数 → 落地全局开关（语言 / 配置目录 / JSON）→ 分发子命令
→ 把任何异常收成人话。子命令实现不参与这里的开关逻辑。

退出码约定（脚本可以据此分流）：
``0`` 成功 · ``1`` 运行期错误 · ``2`` 用法错误 · ``3`` 需要提权 · ``130`` Ctrl-C。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

from .. import __version__
from ..errors import SglCliError
from ..i18n import t
from .output import err_console, fail, info, set_json_mode, warn

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_PERMISSION = 3
EXIT_INTERRUPT = 130

logger = logging.getLogger("sgl_cli")


def _apply_globals(args: object) -> None:
    """把 ``--lang`` / ``--config-dir`` / ``--json`` 变成进程级状态。"""
    from ..config import ConfigManager, get_config, set_config
    from ..i18n.manager import I18nManager, set_i18n

    config_dir = getattr(args, "config_dir", None)
    if config_dir:
        set_config(ConfigManager(config_dir=Path(config_dir).expanduser()))
    # 语言优先级：命令行 ``--lang`` > 配置文件 ``ui.language`` > 环境变量 > 系统 locale。
    # 这里以前读的是顶层 ``get("language")``，而 ``sgl lang zh`` 写的是
    # ``ui.language``（``config/manager.py: set_language``）—— 键径不一致，
    # 存进去的语言永远读不回来，界面只能跟着 locale 跑。
    configured = getattr(args, "lang", None) or get_config().get_language()
    if configured and configured != "auto":
        set_i18n(I18nManager(language=str(configured)))
    else:
        # ``auto`` 也要重新按环境变量猜一次。以前只在“单例还不存在”时才猜，
        # 但 parser 构建帮助文本时已经碰过 ``t()``（``cli/parser.py`` 的
        # ``_build_providers()``），单例早就存在了 —— ``SGL_CLI_LANG=zh`` 就永远不起作用。
        set_i18n(I18nManager())
    set_json_mode(bool(getattr(args, "json", False)))
    _configure_logging()


def _configure_logging() -> None:
    """把 debug 日志写到配置目录，屏幕保持干净。

    出问题时用户只需 ``sgl system info`` 里能看到路径，不必复现给维护者看。
    """
    from ..config import get_config

    level_name = str(get_config().get("log.level", "warning") or "warning").upper()
    handler = logging.NullHandler()
    try:
        path = get_config().config_dir / "sgl-cli.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
    except OSError:  # 配置目录不可写：不能让日志把主流程带崩
        handler = logging.NullHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    root = logging.getLogger("sgl_cli")
    root.handlers[:] = [handler]
    root.setLevel(getattr(logging, level_name, logging.WARNING))
    root.propagate = False


def _split_on_double_dash(argv: list[str]) -> tuple[list[str], bool, list[str]]:
    """按第一个 ``--`` 切开：后半段铁定是透传，不做拼写猜测。"""
    try:
        index = argv.index("--")
    except ValueError:
        return argv, False, []
    return argv[:index], True, argv[index + 1 :]


def _reject_typoed_serve_flags(tokens: Sequence[str]) -> None:
    """拦下 ``--dryrun`` 这种「其实是 sgl 自己的参数挨错了」，别默默发给 sglang。"""
    import difflib

    from .parser import serve_option_strings

    known = sorted(serve_option_strings())
    for token in tokens:
        if not token.startswith("--"):
            continue
        # 先问参数表：--log-level 这类是 sglang 自己的参数，只是不在 sgl-cli
        # 的 argparse 里。不查表就做模糊匹配，会把合法参数当成 --log-file 的拼写错误。
        if _is_schema_argument(token):
            continue
        near = difflib.get_close_matches(token, known, n=1, cutoff=0.7)
        if near:
            fail(t("cli.unknown_flag", flag=token, suggestion=near[0]))
            raise SystemExit(EXIT_USAGE)


def _is_schema_argument(token: str) -> bool:
    """参数表认识的 flag 一律放行（表坏了就当不认识，别拦合法参数）。"""
    try:
        from ..config.schemas import get_schema_manager

        return get_schema_manager().validate_argument_name(token)
    except Exception:  # noqa: BLE001 - 表读不出来时退化为原来的拼写门禁
        return False


def _parse(parser: argparse.ArgumentParser, argv: list[str]) -> argparse.Namespace:
    """解析 argv；``sgl serve`` 的未知参数视作透传给 sglang。

    为什么不用 argparse 的 ``REMAINDER``：它从第一个位置参数之后就开吹，
    ``sgl serve /m --set tp-size=4 --dry-run`` 里的 ``--set`` / ``--dry-run``
    会被当成 sglang 的参数一并下发（旧 bug：报 Unknown argument(s): --set）。
    """
    head, _explicit, tail = _split_on_double_dash(argv)
    args, extras = parser.parse_known_args(head)
    if not (extras or tail):
        return args
    if getattr(args, "command", None) != "serve":
        # 其它命令的未知参数就是挨错了：让 argparse 自己打 usage 错误并 SystemExit。
        return parser.parse_args(argv)
    if extras:
        _reject_typoed_serve_flags(extras)
    existing = list(getattr(args, "passthrough", None) or [])
    args.passthrough = [*existing, *extras, *tail]
    return args


def main(argv: Sequence[str] | None = None) -> int:
    from .parser import build_parser

    parser = build_parser()
    argv_list = list(argv) if argv is not None else list(sys.argv[1:])
    try:
        args = _parse(parser, argv_list)
    except SystemExit as exc:  # argparse 已经打过帮助/错误
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE

    _apply_globals(args)

    command = getattr(args, "command", None)
    if command is None:
        if not sys.stdin.isatty():
            parser.print_help()
            return EXIT_USAGE
        command = "menu"

    from .commands import dispatch

    try:
        return _normalize(dispatch(command, args))
    except KeyboardInterrupt:
        err_console.print(f"\n[dim]{t('cli.interrupted')}[/dim]")
        return EXIT_INTERRUPT
    except SglCliError as exc:
        # 消息与 hint 分两段各打一次：``str(exc)`` 已经把 "hint: …" 拼进消息了，
        # 再 ``info(exc.hint)`` 就是同话说两遍 —— 真机上「装 sglang」那条提示
        # 就是这么连出两次，看着像渲染坏了。
        fail(exc.message)
        if exc.hint:
            info(exc.hint)
        logger.debug("命令失败：%s", exc, exc_info=True)
        return EXIT_PERMISSION if exc.exit_code == 3 else (exc.exit_code or EXIT_ERROR)
    except BrokenPipeError:  # 管道被 less / head 提前关掉
        return EXIT_OK
    except Exception as exc:  # noqa: BLE001 - 兜底：给用户一句人话 + 落盘堆栈
        logger.error("未预期错误：%s", exc, exc_info=True)
        fail(t("cli.unexpected_error", error=f"{type(exc).__name__}: {exc}"))
        warn(t("cli.unexpected_hint"))
        return EXIT_ERROR


def _normalize(code: object) -> int:
    if code is None:
        return EXIT_OK
    try:
        return int(code)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return EXIT_ERROR


__all__ = [
    "main",
    "EXIT_OK",
    "EXIT_ERROR",
    "EXIT_USAGE",
    "EXIT_PERMISSION",
    "EXIT_INTERRUPT",
    "__version__",
]
