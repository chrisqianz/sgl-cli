"""命令树构造（argparse）。

为什么手写 argparse 而不上 typer/click：sgl-cli 是要装进 GPU 机器的运维工具，
依赖越少越好装、越好审计；参考项目同样只用标准库。

约定（DESIGN §7）：
- 任意子命令 ``--json`` → 机器可读走 stdout，人读信息走 stderr。
- ``--dry-run`` 只打印将要执行的 ``sglang serve ...``。
- 退出码 0/1/2/3/4 供 CI 分流。
"""

from __future__ import annotations

import argparse

from ..i18n import t

# serve 自己认识的 ``--flag``，由 _add_serve 填。main 靠它区分「sgl 的参数挨错了」
# 和「这正是要透传给 sglang 的参数」。
_SERVE_OPTIONS: set[str] = set()


def serve_option_strings() -> set[str]:
    """serve 认识的长选项集合（需先调过 :func:`build_parser`）。"""
    return set(_SERVE_OPTIONS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sgl",
        description=t("cli.description"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=t("cli.epilog"),
    )
    parser.add_argument("--version", action="version", version=_version_string())
    parser.add_argument(
        "--lang",
        choices=["zh", "en"],
        default=None,
        help=t("cli.opt.lang"),
    )
    parser.add_argument(
        "--config-dir",
        default=None,
        help=t("cli.opt.config_dir"),
    )
    # 顶层也接受 --json，让 ``sgl --json list`` 这种前置写法能用
    parser.add_argument("--json", action="store_true", default=False, help=t("cli.opt.json"))
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    _add_serve(sub)
    _add_stop(sub)
    _add_list(sub)
    _add_dashboard(sub)
    _add_logs(sub)
    _add_profile(sub)
    _add_import(sub)
    _add_model(sub)
    _add_config(sub)
    _add_schema(sub)
    _add_system(sub)
    _add_lang(sub)
    _add_menu(sub)
    return parser


def _global_flags() -> argparse.ArgumentParser:
    """可复用的全局参数表。

    ``SUPPRESS`` 是必要的：argparse 在解析子命令时会把子解析器的 default 盖回
    args 上，写成 ``default=None`` 会让 ``sgl --lang en list`` 里的 ``en`` 又被清掉。
    """
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--lang", choices=["zh", "en"], default=argparse.SUPPRESS, help=t("cli.opt.lang")
    )
    shared.add_argument("--config-dir", default=argparse.SUPPRESS, help=t("cli.opt.config_dir"))
    return shared


def _sub(sub, name: str, **kwargs):  # noqa: ANN001
    """注册子命令，并让它也接受全局参数。

    运维同学实际敲的是 ``sgl list --json`` 而不是 ``sgl --json list``，
    两种顺序都得能用，所以全局参数同时挂在父、子解析器上。
    """
    kwargs.setdefault("parents", [_global_flags()])
    return sub.add_parser(name, **kwargs)


def _version_string() -> str:
    from .. import __version__

    return f"sgl-cli {__version__}"


def _json_flag(sub: argparse.ArgumentParser) -> None:
    # SUPPRESS：不写 default，保住顶层 ``--json`` 已解析到的值
    sub.add_argument(
        "--json", action="store_true", default=argparse.SUPPRESS, help=t("cli.opt.json")
    )


# ---------------------------------------------------------------- 服务生命周期


def _add_serve(sub) -> None:  # noqa: ANN001
    p = _sub(
        sub, "serve", help=t("cli.help.serve"), formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("model", nargs="?", help=t("cli.arg.model"))
    p.add_argument("-p", "--profile", default=None, help=t("cli.arg.profile"))
    p.add_argument("--host", default=None, help=t("cli.arg.host"))
    p.add_argument("--port", type=int, default=None, help=t("cli.arg.port"))
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=t("cli.arg.set"),
    )
    p.add_argument("--enable-metrics", dest="enable_metrics", action="store_true", default=None)
    p.add_argument("--no-metrics", dest="enable_metrics", action="store_false")
    p.add_argument("--dry-run", action="store_true", help=t("cli.arg.dry_run"))
    p.add_argument("--background", action="store_true", help=t("cli.arg.background"))
    p.add_argument("--dashboard", action="store_true", help=t("cli.arg.dashboard"))
    p.add_argument("--no-wait", dest="wait_ready", action="store_false", default=True)
    p.add_argument("--ready-timeout", type=float, default=None)
    p.add_argument("--log-file", default=None, help=t("cli.arg.log_file"))
    # ``sgl serve --profile x --json`` 也得能用：这里不注册 --json，它就会作为
    # “透传参数”被当成 sglang 的 flag 下发，变成 Unknown argument(s): --json。
    _json_flag(p)
    # 透传参数不用 REMAINDER 收：REMAINDER 从第一个位置参数之后就开吹，
    # ``sgl serve /m --set tp-size=4 --dry-run`` 里的 --set / --dry-run 会被当
    # 成 sglang 的参数一并下发（旧 bug：报 “Unknown argument(s): --set”）。
    # 现在由 cli/__init__.py:_parse 用 parse_known_args 收 extras。
    p.set_defaults(func="serve", passthrough=[])
    p.epilog = t("cli.arg.passthrough_example")
    _SERVE_OPTIONS.update(opt for action in p._actions for opt in action.option_strings)


def _add_stop(sub) -> None:  # noqa: ANN001
    p = _sub(sub, "stop", help=t("cli.help.stop"))
    p.add_argument("target", nargs="?", default=None, help=t("cli.arg.target"))
    p.add_argument("--force", action="store_true", help=t("cli.arg.force"))
    p.add_argument("--all", dest="all_servers", action="store_true", help=t("cli.arg.all"))
    p.set_defaults(func="stop")


def _add_list(sub) -> None:  # noqa: ANN001
    for name in ("list", "status"):
        p = _sub(sub, name, help=t("cli.help.list"))
        _json_flag(p)
        p.add_argument("--watch", action="store_true", help=t("cli.arg.watch"))
        p.set_defaults(func="list")


def _add_dashboard(sub) -> None:  # noqa: ANN001
    p = _sub(sub, "dashboard", help=t("cli.help.dashboard"))
    p.add_argument("port", nargs="?", type=int, default=None, help=t("cli.arg.port"))
    p.add_argument("--url", default=None, help=t("cli.arg.url"))
    p.add_argument("--refresh-ms", type=int, default=None, help=t("cli.arg.refresh_ms"))
    p.add_argument("--history", type=int, default=None, help=t("cli.arg.history"))
    p.add_argument(
        "--layout",
        default=None,
        choices=["grid", "ops", "perf", "focus", "overview"],
        help=t("cli.arg.layout"),
    )
    p.add_argument("--pane", action="append", default=[], metavar="ID", help=t("cli.arg.pane"))
    p.add_argument(
        "--logs-path",
        dest="log_file",
        default=None,
        metavar="FILE",
        help=t("cli.arg.logs_path"),
    )
    p.add_argument("--once", action="store_true", help=t("cli.arg.once"))
    _json_flag(p)
    p.set_defaults(func="dashboard")


def _add_logs(sub) -> None:  # noqa: ANN001
    p = _sub(sub, "logs", help=t("cli.help.logs"))
    p.add_argument("port", nargs="?", type=int, default=None)
    p.add_argument("-n", "--lines", type=int, default=50)
    p.add_argument("-f", "--follow", action="store_true")
    p.add_argument("--grep", default=None, help=t("cli.arg.grep"))
    p.add_argument("--level", default=None, choices=["debug", "info", "warning", "error"])
    p.add_argument("--raw", action="store_true", help=t("cli.arg.raw"))
    p.add_argument(
        "--logs-path",
        dest="log_file",
        default=None,
        metavar="FILE",
        help=t("cli.arg.logs_path"),
    )
    _json_flag(p)
    p.set_defaults(func="logs")


# ---------------------------------------------------------------- 配置与元数据


def _add_profile(sub) -> None:  # noqa: ANN001
    p = _sub(sub, "profile", help=t("cli.help.profile"))
    ps = p.add_subparsers(dest="action", metavar="ACTION")
    for name in ("list", "show", "create", "edit", "delete", "duplicate", "export", "import"):
        sp = _sub(ps, name, help=t(f"cli.help.profile_{name}"))
        sp.add_argument("name", nargs="?", default=None)
        sp.add_argument("file", nargs="?", default=None)
        # create 与 edit 共用同一套编辑参数。以前只挂在 create 上：
        # ``sgl profile edit x --set tp-size=4`` 先被 argparse 拒（unrecognized
        # arguments），不写 --set 时 cmd_profile 读 args.overrides 又直接
        # AttributeError —— 「修改配置」这条路径等于不存在。
        if name in ("create", "edit"):
            sp.add_argument("--model", default=None)
            sp.add_argument("--set", dest="overrides", action="append", default=[])
            sp.add_argument(
                "--env",
                dest="env",
                action="append",
                default=[],
                metavar="KEY=VALUE",
                help=t("cli.opt.profile_env"),
            )
            sp.add_argument(
                "--unset-env",
                dest="unset_env",
                action="append",
                default=[],
                metavar="KEY",
                help=t("cli.opt.profile_unset_env"),
            )
            # 表单里能删参数（输 -），命令行也要有一条对等的路：官方高配格导进来
            # 的 --speculative-* 想撤掉，不该逼用户去菜单里挖。
            sp.add_argument(
                "--unset",
                dest="unset_flags",
                action="append",
                default=[],
                metavar="FLAG",
                help=t("cli.opt.profile_unset"),
            )
            sp.add_argument("--description", default=None)
        if name == "duplicate":
            sp.add_argument("--to", default=None)
        if name in ("export", "import"):
            sp.add_argument("--out", default=None)
            sp.add_argument("--in", dest="infile", default=None)
        _json_flag(sp)
    p.set_defaults(func="profile")


def _add_import(sub) -> None:  # noqa: ANN001
    """``sgl import``：官方启动配方 → 本地配置文件（项目的主路径）。"""
    p = _sub(sub, "import", help=t("cli.help.import"))
    kinds = p.add_subparsers(dest="kind", metavar="KIND")
    rp = _sub(kinds, "recipes", help=t("cli.help.import_recipes"))
    rp.add_argument("--vendor", default=None, help=t("cli.opt.import_vendor"))
    _json_flag(rp)
    for name, positional in (("recipe", "id"), ("command", "text"), ("file", "path")):
        sp = _sub(kinds, name, help=t(f"cli.help.import_{name}"))
        sp.add_argument(positional, nargs="?", default=None)
        sp.add_argument("--name", default=None, help=t("cli.opt.import_name"))
        sp.add_argument("--model", default=None, help=t("cli.opt.import_model"))
        sp.add_argument("--dry-run", dest="dry_run", action="store_true", default=False)
        sp.add_argument("--force", action="store_true", default=False)
        _json_flag(sp)
    p.set_defaults(func="import")


def _add_model(sub) -> None:  # noqa: ANN001
    p = _sub(sub, "model", help=t("cli.help.model"))
    ms = p.add_subparsers(dest="action", metavar="ACTION")
    lp = _sub(ms, "list", help=t("cli.help.model_list"))
    _json_flag(lp)
    sp = _sub(ms, "scan", help=t("cli.help.model_scan"))
    sp.add_argument("--dir", dest="directory", default=None)
    _json_flag(sp)
    rm = _sub(ms, "rm", help=t("cli.help.model_rm"))
    rm.add_argument("name")
    p.set_defaults(func="model")


def _add_config(sub) -> None:  # noqa: ANN001
    p = _sub(sub, "config", help=t("cli.help.config"))
    cs = p.add_subparsers(dest="action", metavar="ACTION")
    for name in ("show", "set", "unset", "reset", "path"):
        sp = _sub(cs, name, help=t(f"cli.help.config_{name}"))
        sp.add_argument("key", nargs="?", default=None)
        sp.add_argument("value", nargs="?", default=None)
        _json_flag(sp)
    p.set_defaults(func="config")


def _add_schema(sub) -> None:  # noqa: ANN001
    p = _sub(sub, "schema", help=t("cli.help.schema"))
    ss = p.add_subparsers(dest="action", metavar="ACTION")
    for name in ("show", "list", "sync", "diff", "groups"):
        sp = _sub(ss, name, help=t(f"cli.help.schema_{name}"))
        sp.add_argument("arg", nargs="?", default=None)
        sp.add_argument("--sglang", default=None, help=t("cli.arg.sglang_binary"))
        sp.add_argument("--limit", type=int, default=None)
        _json_flag(sp)
    p.set_defaults(func="schema")


# ---------------------------------------------------------------- 环境与语言


def _add_system(sub) -> None:  # noqa: ANN001
    p = _sub(sub, "system", help=t("cli.help.system"))
    ys = p.add_subparsers(dest="action", metavar="ACTION")
    for name in ("info", "gpu", "doctor"):
        sp = _sub(ys, name, help=t(f"cli.help.system_{name}"))
        _json_flag(sp)
    p.set_defaults(func="system")


def _add_lang(sub) -> None:  # noqa: ANN001
    p = _sub(sub, "lang", help=t("cli.help.lang"))
    ls = p.add_subparsers(dest="action", metavar="ACTION")
    lp = _sub(ls, "list", help=t("cli.help.lang_list"))
    _json_flag(lp)
    sp = _sub(ls, "set", help=t("cli.help.lang_set"))
    sp.add_argument("code", metavar="LANG")  # 不写 choices：让 cmd_lang 给出带候选项的友好提示
    _json_flag(sp)
    p.set_defaults(func="lang", action="list", code=None)


def _add_menu(sub) -> None:  # noqa: ANN001
    # ``sgl menu`` 与不带命令启动等价，方便脚本里显式调用
    p = _sub(sub, "menu", help=t("cli.help.menu"))
    p.set_defaults(func="menu")
