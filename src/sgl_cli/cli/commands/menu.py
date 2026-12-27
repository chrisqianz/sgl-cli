"""``sgl`` 无参数时的主菜单 —— 项目的主入口体验。

主页面与操作方式对齐 vllm-cli（``ui/welcome.py`` + ``ui/menu.py::show_main_menu``）：

1. 进程序先打一次主页面（:func:`~sgl_cli.ui.welcome.show_welcome`，含块字符字标与
   GPU / 系统面板），之后每轮只重复一次方向键单选，标题就是 ``menu.title``；
2. 菜单项是**任务**而不是子命令名 —— 快速启动 / 档位启动 / 自定义参数 / 实时看板 /
   模型管理 / 系统信息 / 设置 / 退出，和 vllm-cli 的 Quick Serve / Serve with
   Profile / Serve with Custom Config / … 一一对位；
3. 有活跃服务时顶部多一条 ``运行中的服务 (n)``，对应 vllm-cli 的
   ``Monitor Active Servers (n)``，位置和语义都一样；
4. 选项显示的是译文、返回的是稳定动作键（vllm-cli 的 ``option_map`` 那套），
   语言切换不会改坏流程分发。

vllm-cli 的 Multi-Model Proxy 与 Weight Cache Preload 在 sglang 侧没有对应物，
那两个位置放的是本项目的旗舰：多窗口实时看板。

菜单只做"选什么"，真正干活的是各 ``cmd_*``：两边共用同一份实现，所以菜单里看到的
和脚本里跑的是同一套行为，不存在"菜单版"和"CLI 版"分叉。
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from ...config import get_config
from ...config.schemas import get_schema_manager
from ...i18n import t
from ...server import get_server_manager
from ...ui.common import confirm, pause, prompt_multiline, prompt_text
from ...ui.dashboard.app import LAYOUT_PRESETS
from ...ui.navigation import BACK, unified_prompt
from ...ui.welcome import show_welcome
from ..output import fail, info, plain, success, warn

logger = logging.getLogger(__name__)

#: 主菜单固定项：``(动作键, 文案键)``。顺序即显示顺序，对位 vllm-cli 的
#: ``options_config``；``running_servers`` 是条件项，见 :func:`_main_menu_choice`。
_MENU_ITEMS: tuple[tuple[str, str], ...] = (
    ("quick_serve", "menu.quick_serve"),
    ("profile_serve", "menu.profile_serve"),
    ("profiles", "menu.profiles"),
    ("custom_config", "menu.custom_config"),
    ("import_recipes", "menu.import_recipes"),
    ("dashboard", "menu.dashboard"),
    ("model_mgmt", "menu.model_mgmt"),
    ("system_info", "menu.system_info"),
    ("settings", "menu.settings"),
    ("quit", "menu.quit"),
)


def cmd_menu(args: argparse.Namespace) -> int:  # noqa: ARG001 - 与其它 cmd_* 同签名
    """主菜单主循环：主页面一次，之后选一项做一项，回主菜单直到退出。"""
    from ...system import get_prober

    show_welcome(get_prober().probe().to_detection())
    while True:
        action = _main_menu_choice()
        if action is None or action == "quit":
            console_bye()
            return 0
        flow = _FLOWS.get(action)
        if flow is None:  # pragma: no cover - 只有表与菜单项写歪了才会到这儿
            warn(t("menu.command_failed", command=action, code="?"))
            continue
        if flow() == "quit":
            console_bye()
            return 0


def console_bye() -> None:
    """退出时那一句再见。单独一个函数是因为两个退出分支都要说。"""
    from ...ui.common import console

    console.print(f"  [dim]{t('menu.goodbye')}[/dim]")


# ------------------------------------------------------------------ 主菜单屏


def _main_menu_choice() -> str | None:
    """一屏主菜单：有服务时顶部插一条 ``运行中的服务 (n)``。

    显示译文、返回动作键：inquirer 只认显示文本，所以自己存一张
    文本 → 动作键 的表（vllm-cli 的 ``option_map`` 同款）。
    """
    options: list[tuple[str, str]] = []
    servers = _running_servers()
    if servers:
        options.append(("running_servers", t("menu.running_servers", count=len(servers))))
    options.extend((action, t(key)) for action, key in _MENU_ITEMS)

    picked = unified_prompt(
        "action", t("menu.title"), [label for _a, label in options], allow_back=False
    )
    if picked is None:
        return None
    for action, label in options:
        if label == picked:
            return action
    # 显示文本没对上任何一个动作键：当退出处理，别蒙眼挑一个
    logger.warning("menu: unmatched selection %r", picked)
    return None


def _running_servers() -> list[dict[str, Any]]:
    """当前活跃服务列表。主菜单和"运行中的服务"屏共用同一次探测。"""
    from .server_cmds import _collect_rows  # 私有函数：与 cmd_list 同一套三路探测

    try:
        return _collect_rows(get_server_manager())
    except Exception as exc:  # noqa: BLE001 - 主菜单不该因为探测炸了就开不了
        logger.warning("menu: 探测活跃服务失败：%s", exc)
        return []


# ------------------------------------------------------------------ 公共小工具


def _pick(items: list[str], message: str, *, default: str | None = None) -> str | None:
    """带「← 返回」的单选。

    不用 ``navigation.choose_one`` —— 它 ``allow_back=False``，作为"屏"用的话
    用户只能 Ctrl-C 才能走脱。菜单里所有"进一层"的地方都要能明确返回上一级，
    返回和 Ctrl-C 一律当作"取消这一层"处理（调用方都判 ``None``）。
    """
    picked = unified_prompt("pick", message, items, allow_back=True, default=default)
    if picked is None or picked == BACK:
        return None
    return picked


def _ns(**kwargs: Any) -> argparse.Namespace:
    """补齐 cmd_* 会读到的字段，缺省值与 argparse 定义保持一致。"""
    base = {
        "json": False,
        "model": None,
        "profile": None,
        "overrides": [],
        "passthrough": [],
        "arguments": None,
        "host": None,
        "port": None,
        "enable_metrics": None,
        "dry_run": False,
        "background": False,
        "wait_ready": True,
        "ready_timeout": None,
        "dashboard": False,
        "watch": False,
        "lines": 200,
        "grep": None,
        "level": None,
        "raw": False,
        "follow": False,
        "all_servers": False,
        "target": None,
        "once": False,
        "refresh_ms": None,
        "history": None,
        "layout": None,
        "pane": None,
        "force": False,
        "action": None,
        "url": None,
        "key": None,
        "value": None,
        "name": None,
        "code": None,
        "directory": None,
        "description": None,
        "arg": None,
        "limit": None,
        "file": None,
        "sglang": None,
    }
    base.update(kwargs)
    return argparse.Namespace(**base)


def _run(command: str, ns: argparse.Namespace) -> str | None:
    """跑一个子命令，失败就提示 + 停一下，别让异常掀翻菜单。"""
    from . import dispatch

    code = dispatch(command, ns)
    if code not in (0, None):
        warn(t("menu.command_failed", command=command, code=code))
    pause()
    return None


def _serve_and_offer_dashboard(ns: argparse.Namespace) -> str | None:
    """serve 成功后把「打开实时看板」直接递到手边，而不是把人送回主菜单自己找。

    看板是本项目的旗舰（菜单注释里自己写的），可启动完成后入口却藏在主菜单
    某一格 —— 刚等完启动、最想看到它的那一刻，恰恰要用户自己绕路。启动失败
    不问（拿 manager.running 说话，不拿退出码猜）。
    """
    result = _run("serve", ns)
    try:
        running = get_server_manager().running
    except Exception as exc:  # noqa: BLE001 - 探测失败就别推销看板
        logger.warning("menu: 启动后探测服务状态失败：%s", exc)
        running = False
    if not running:
        return result
    picked = _pick(
        [t("menu.open_dashboard"), t("menu.back_to_menu")],
        t("menu.launched_next"),
    )
    if picked == t("menu.open_dashboard"):
        _dashboard_flow()
    return result


def _capture(func: Any, ns: argparse.Namespace) -> None:
    try:
        func(ns)
    except Exception as exc:  # noqa: BLE001 - 菜单里任何异常都不该退出程序
        from ...errors import SglCliError

        if isinstance(exc, SglCliError):
            fail(str(exc))
            if exc.hint:
                info(exc.hint)
        else:
            fail(f"{type(exc).__name__}: {exc}")


def _ask_port(default: Any) -> int | None:
    """问启动端口。问不出数就回退（有默认用默认，没默认用 30000），
    绝不把 ``None`` 递下去 —— 上游 ``cmd_start`` 收到 None 会直接报错退出。"""
    raw = prompt_text(t("menu.port_prompt"), default=str(default) if default else "")
    if raw is None or not raw:
        return int(default or 30000)
    try:
        return int(raw)
    except ValueError:
        warn(t("menu.port_invalid", value=raw))
        return int(default) if default else 30000


def _ask_model(default: str | None = None) -> str | None:
    """手动输入模型路径。默认值取"最近用过的那个"，让回车就能重跑上一次。"""
    return prompt_text(t("menu.model_prompt"), default=default or "")


def _recent_models() -> list[str]:
    """最近成功启动过的模型；读不到就当没有，菜单不能因此打不开。"""
    from ...config.profiles import recent_models

    try:
        return recent_models(get_config().recent_models_file)
    except Exception:  # noqa: BLE001 - 学习数据坏了不该挡启动
        return []


def _recent_model() -> str | None:
    recent = _recent_models()
    if recent:
        return recent[0]
    profiles = get_config().list_profiles()
    for profile in reversed(profiles):
        if getattr(profile, "model_path", None):
            return str(profile.model_path)
    return None


def _model_candidates() -> list[str]:
    """最近用过的 + 档位里存着的，去重保序。"""
    seen: dict[str, None] = {}
    for model in _recent_models():
        seen.setdefault(model, None)
    for profile in get_config().list_profiles():
        model = str(getattr(profile, "model_path", "") or "")
        if model:
            seen.setdefault(model, None)
    return list(seen)


def _pick_model(default: str | None = None) -> str | None:
    """选模型：最近/档位里的直接点，没列出来的再扫描或手输。

    以前这里只有一行自由文本 —— 用户刚 ``sgl model scan`` 出来的路径还得自己
    复制粘贴。现在把候选摆出来，把"记路径"也省掉。
    """
    candidates = _model_candidates()
    manual = t("menu.model_manual")
    scan = t("menu.model_scan")
    picked = _pick([*candidates, scan, manual], t("menu.model_pick"))
    if picked is None:
        return None
    if picked == manual:
        return _ask_model(default)
    if picked == scan:
        from .config_cmds import _scan_models

        found = _scan_models(None)
        if not found:
            info(t("menu.model_scan_empty"))
            return _ask_model(default)
        names = sorted(found)
        labels = [f"{name}  ·  {found[name]}" for name in names]
        chosen = _pick(labels, t("menu.model_scan_pick"))
        if chosen is None:
            return None
        return found[names[labels.index(chosen)]]
    return picked


def _ensure_profile_model(profile: Any, config: Any | None = None) -> str | None:
    """内置档位没有模型：就地选一个并另存为同名用户档位。

    内置档位以前全是 ``model_path=""``，选它启动只会得到一句
    ``Missing model path`` —— "内置"只内置了参数，没内置到能启动。这里在选中时
    补上模型并落盘；下一次它就是一个直接可用的用户档位。
    """
    if getattr(profile, "model_path", None):
        return str(profile.model_path)
    if config is None:
        config = get_config()
    model = _pick_model(_recent_model())
    if not model:
        return None
    was_builtin = bool(getattr(profile, "builtin", False))
    profile.model_path = model
    config.save_profile(profile)
    if was_builtin:
        info(t("profile.forked_builtin", name=profile.name))
    return model


def _server_rows_or_none() -> list[dict[str, Any]] | None:
    # 只报一次、不 pause：调用方拿 None 直接回主菜单，菜单重绘就是收尾。
    # 这里 pause + 下一屏 _dashboard_flow 再报一次 + 再 pause，正是用户看到的
    # 「按回车继续 / 当前没有运行中的服务 / 按回车继续」三连。
    rows = _running_servers()
    if not rows:
        info(t("menu.no_running_server"))
        return None
    return rows


def _row_label(row: dict[str, Any]) -> str:
    """一行的显示文本：``端口 状态 模型``。"""
    port = row.get("port") if row.get("port") is not None else t("common.na")
    status = row.get("status") or t("common.status")
    model = row.get("model") or t("common.na")
    return f":{port}  {status}  {model}"


# ------------------------------------------------------------------ 启动类流程


def _offer_recommendation(model: str) -> dict[str, Any]:
    """按模型 + GPU 给一组建议参数；用户不采纳就返回空。

    分两档确认：``arguments`` 是「不填就起不来 / 明显不优」，一次确认；
    ``optional`` 是 MoE 的专家并行这类优化开关，改的是吞吐与正确性的取舍，
    单独确认。打包成一个「是」等于替用户做了一个他不认识的调用。
    """
    from ...config.recommend import optional_summary, recommend_arguments, summary

    try:
        rec = recommend_arguments(model)
    except Exception as exc:  # noqa: BLE001 - 推荐失败不该挡启动
        logger.debug("recommendation failed: %s", exc)
        return {}
    if not rec.has_any:
        return {}
    plain(f"  [dim]{t('menu.recommendation', summary=summary(rec))}[/dim]")
    for note in rec.notes:
        info(f"  {note}")
    adopted: dict[str, Any] = {}
    if rec.arguments and confirm(t("menu.apply_recommendation"), destructive=False):
        adopted.update(rec.arguments)
    if rec.optional:
        options = optional_summary(rec)
        if confirm(t("menu.apply_optional", options=options), destructive=False):
            adopted.update(rec.optional)
    return adopted


def _offer_last_run(model: str, *, profile_name: str | None = None) -> dict[str, Any]:
    """这台机器上真起来过的那组参数 —— 比通用推算更值得先问。

    档位里存的参数是「当初在别的机器 / 别的卡数下调出来的」，换到这台机器上
    未必还成立；``--tp-size`` 4 挪到 8 卡机上就是白浪费一半卡。所以先看事实
    （这台机器上次就这么起来了），再由调用方退到推算（:func:`_offer_recommendation`，
    见 :func:`_quick_serve_flow` 与 :func:`_launch_profile` 的 ``or``）。
    """
    from ...config.profiles import last_successful_run

    try:
        run = last_successful_run(
            get_config().usage_history_file,
            model=None if profile_name else model,
            profile=profile_name,
        )
    except Exception as exc:  # noqa: BLE001 - 历史读不出来就退回推荐
        logger.debug("usage history unreadable: %s", exc)
        return {}
    arguments = dict((run or {}).get("arguments") or {})
    if not arguments:
        return {}
    listed = " ".join(f"{flag} {value}".rstrip() for flag, value in sorted(arguments.items()))
    plain(f"  [dim]{t('menu.last_run_ok', when=_when((run or {}).get('at')), args=listed)}[/dim]")
    if confirm(t("menu.use_last_run"), destructive=False):
        return arguments
    return {}


def _offer_save_profile(model: str, arguments: dict[str, Any]) -> None:
    """把刚选好的参数存成一个新档位（自定义参数 / 快速启动的改动落盘）。

    以前这两条路改的参数只活这一次启动：关掉菜单再开，等于没改过。
    参数为空就别问 —— 存一个空档位没有意义。保存失败只 warn，不挡启动。
    """
    if not arguments:
        return
    if not confirm(t("menu.save_as_profile"), destructive=False):
        return
    default_name = Path(model).name or "custom"
    name = prompt_text(t("menu.profile_name_prompt"), default=default_name)
    if not name:
        return
    from ...config.profiles import Profile

    try:
        get_config().save_profile(Profile(name=name, model_path=model, arguments=dict(arguments)))
    except Exception as exc:  # noqa: BLE001 - 存档失败不该挡住启动
        warn(t("menu.save_failed", error=str(exc)))
        return
    success(t("profile.saved", name=name))


def _offer_persist_reuse(profile: Any, reuse: dict[str, Any]) -> None:
    """把「这台机器验证过的参数」存进档位本身，而不是只当一次覆盖。

    档位启动时空档位会拿历史 / 推算顶上，但以前顶完就扔：下次进来还得
    再问一遍。用户确认后合并进 ``profile.arguments`` 落盘，之后就是档位
    自己的参数了。``_ProfileConfig`` 这类测试桩没有 ``save_profile`` 时
    只记日志、不抛。
    """
    if not reuse:
        return
    if not confirm(t("menu.save_reuse_to_profile", name=profile.name), destructive=False):
        return
    save = getattr(get_config(), "save_profile", None)
    if save is None:  # pragma: no cover - 只有测试桩会走到这儿
        logger.debug("no save_profile on config; skipping reuse persistence")
        return
    try:
        profile.arguments = {**dict(getattr(profile, "arguments", {}) or {}), **reuse}
        save(profile)
    except Exception as exc:  # noqa: BLE001 - 存档失败不该挡住启动
        warn(t("menu.save_failed", error=str(exc)))
        return
    success(t("profile.saved", name=profile.name))


def _note_last_failure(profile_name: str) -> None:
    """这个档位上次在这台机器上没起来 → 启动前先说一句，别让人白等十分钟。"""
    from ...config.profiles import read_runs

    try:
        runs = read_runs(get_config().usage_history_file)
    except Exception as exc:  # noqa: BLE001 - 提示性质，读不出来就算了
        logger.debug("usage history unreadable: %s", exc)
        return
    for run in runs:  # 新的在前：只看这个档位最近的一次
        if run.get("profile") != profile_name:
            continue
        if run.get("ok"):
            return
        plain(f"  [yellow]{t('menu.last_run_failed', when=_when(run.get('at')))}[/yellow]")
        return


def _when(stamp: Any) -> str:
    """时间戳 → ``2026-12-11 14:03``。坏值给 ``?``，不为了显示问题抛栈。"""
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(stamp)))
    except (TypeError, ValueError):
        return "?"


def _quick_serve_flow() -> str | None:
    """快速启动：模型 + 端口，参数按模型/硬件给建议，确认后才起。"""
    defaults = get_server_manager().config.get_server_defaults()
    model = _pick_model(_recent_model())
    if not model:
        return None
    port = _ask_port(defaults.get("port"))
    # 先问事实再问推算：这台机器上真起来过的那组参数，比按卡数现算是更强的先验。
    arguments = _offer_last_run(model) or _offer_recommendation(model)
    _show_argv(model, arguments, host=defaults.get("host"), port=port)
    if not confirm(t("menu.confirm_launch"), destructive=False):
        return None
    return _serve_and_offer_dashboard(
        _ns(
            model=model,
            host=defaults.get("host"),
            port=port,
            arguments=arguments,
            background=False,
            dashboard=False,
        )
    )


def _profile_serve_flow() -> str | None:
    """档位启动：挑档位 → 看一命令 → 确认 → 启动。

    那一命令不是装饰：档位里存了什么、端口最后是什么，得人跟一眼才能
    相信启动的就是自己刚选的那个（vllm-cli 的 Serve with Profile 也是这个顺序）。
    """
    config = get_config()
    profiles = config.list_profiles()
    if not profiles:
        info(t("profile.empty"))
        pause()
        return None
    names = [f"{p.name}  ·  {p.model_path or t('menu.model_unset')}" for p in profiles]
    picked = _pick(names + [t("menu.profiles")], t("menu.pick_profile"))
    if picked is None:
        return None
    if picked == t("menu.profiles"):
        return _profiles_flow()
    profile = profiles[names.index(picked)]
    model = _ensure_profile_model(profile, config)
    if not model:
        return None
    return _launch_profile(profile, model)


def _launch_profile(profile: Any, model: str) -> str | None:
    """档位启动的后半程：提醒 → 补参数 → 回显那一命令 → 确认 → 起。

    主菜单的「档位启动」和档位管理屏里的「启动」都走这里，避免两条路径
    一条记得问「这台机器上验证过的那组参数」、另一条不记得。
    """
    defaults = get_server_manager().config.get_server_defaults()
    port = _ask_port(defaults.get("port"))
    _note_last_failure(profile.name)
    # 档位自己没带参数时（手建的空档位、只填了模型），先拿这台机器上跑起来过的那组
    # 参数顶上，没有记录就拿推算顶；档位里明明写了参数就不去越俎代庖，那是用户自己的决定。
    # 顺序与「快速启动」一致：先问事实再问推算（_quick_serve_flow），两条启动路径
    # 不该一条有推算兼底、另一条让人对着空参数表发呆。
    reuse = (
        {}
        if profile.arguments
        else _offer_last_run(model, profile_name=profile.name) or _offer_recommendation(model)
    )
    arguments = {**profile.arguments, **reuse}
    _show_argv(
        model,
        arguments,
        host=defaults.get("host"),
        port=port,
        environment=_profile_environment(profile),
    )
    # 顶上的参数先问要不要写回档位：写回之后这条路径就不再「每次都问」。
    _offer_persist_reuse(profile, reuse)
    if not confirm(t("menu.confirm_launch"), destructive=False):
        return None
    return _serve_and_offer_dashboard(
        _ns(
            profile=profile.name,
            model=None,
            host=defaults.get("host"),
            port=port,
            enable_metrics=None,
            background=False,
            dashboard=False,
            # 沿用历史参数时把它们当 ``--set`` 覆盖递下去：cmd_serve 的合并顺序
            # 是 命令行 > 档位，正好让「这台机器验证过的」压过档位里的旧值。
            overrides=[_as_assignment(flag, value) for flag, value in reuse.items()],
        )
    )


def _as_assignment(flag: str, value: Any) -> str:
    """``("--enable-dp-attention", True)`` → ``"--enable-dp-attention=true"``。"""
    rendered = str(value).lower() if isinstance(value, bool) else str(value)
    return f"{flag}={rendered}"


def _profile_environment(profile: Any) -> dict[str, str]:
    """档位环境变量；旧数据/测试桩没有这个字段时当空。"""
    return dict(getattr(profile, "environment", {}) or {})


def _show_argv(
    model: str,
    arguments: dict[str, Any],
    *,
    host: str | None,
    port: int | None,
    environment: dict[str, str] | None = None,
) -> None:
    """把要发出去的完整命令打出来 —— 确认之前的最后一跟。"""
    from ...ui.argform import render_argv

    config = get_server_manager().config
    argv = render_argv(
        model,
        arguments,
        binary=config.get_sglang_binary(),
        host=host,
        port=port,
        environment=environment,
        enable_metrics=config.get_auto_metrics(),
        use_launch_module=bool(config.get("server.defaults.use_launch_module", False)),
    )
    plain(f"  [dim]{argv}[/dim]")


def _custom_config_flow() -> str | None:
    """自定义参数：模型 + 端口 + **从参数表里选**，回显命令后再启动。

    以前这条让人手敲 ``name=value`` —— 那是把「记参数」的活儿退回给用户，
    跟项目的第一原则相反。现在走 :func:`~sgl_cli.ui.argform.browse_arguments`：
    按分组翻、选中就给控件、参数表里没的键单独列出来。手敲仍然在，
    但只作为表单里的一个高级入口和「一个参数都没挑」时的兑底。
    """
    from ...ui.argform import browse_arguments

    defaults = get_server_manager().config.get_server_defaults()
    model = _pick_model(_recent_model())
    if not model:
        return None
    port = _ask_port(defaults.get("port"))
    initial = _offer_recommendation(model)
    arguments = browse_arguments(initial, title=t("menu.custom_config"))
    if arguments is None:  # Ctrl-C：整次作废
        return None
    # 表单里改的参数以前只活这一次启动 —— 和「模型配置管理」比起来像没改过。
    # 选完就问要不要存成档位，之后「档位启动」里直接能挑到。
    _offer_save_profile(model, arguments)
    overrides: list[str] = []
    if not arguments and confirm(t("menu.offer_manual"), destructive=False):
        collected = _collect_overrides()
        if collected is None:
            return None
        overrides = collected

    _show_argv(model, arguments, host=defaults.get("host"), port=port)
    if overrides:
        plain(f"  [dim]+ {' '.join(overrides)}[/dim]")
    if not confirm(t("menu.confirm_launch"), destructive=False):
        return None
    return _serve_and_offer_dashboard(
        _ns(
            model=model,
            host=defaults.get("host"),
            port=port,
            overrides=overrides,
            arguments=arguments,
        )
    )


def _collect_overrides() -> list[str] | None:
    """收 ``name=value`` 参数，空行结束。Ctrl-C 视作取消。"""
    overrides: list[str] = []
    info(t("menu.custom_hint"))
    while True:
        raw = prompt_text(t("menu.custom_prompt", count=len(overrides)))
        if raw is None:
            return None if not overrides else overrides
        raw = raw.strip()
        if not raw:
            return overrides
        if "=" not in raw:
            warn(t("menu.custom_invalid", value=raw))
            continue
        overrides.append(raw)


# ------------------------------------------------------------------ 官方配方导入


def _import_flow() -> str | None:
    """官方配方导入：cookbook / 特性文档 / 粘贴命令 / 本地文件。

    以前只有 ``sgl import recipe …`` 这一条路，用户得先知道命令和配方 id。
    现在菜单里能直接翻厂商、选模型，导入完就得到一个可启动档位。
    """
    labels = [
        t("menu.import_cookbook"),
        t("menu.import_feature"),
        t("menu.import_command"),
        t("menu.import_file"),
    ]
    picked = _pick(labels, t("menu.import_recipes"))
    if picked is None:
        return None
    if picked == t("menu.import_cookbook"):
        return _import_cookbook_flow()
    if picked == t("menu.import_feature"):
        return _import_feature_flow()
    if picked == t("menu.import_command"):
        # 多行粘贴必须用 prompt_multiline：prompt_text 只读一行，尾巴反斜杠
        # 会让 shlex 报错，剩下的行还会留在 stdin 里毒害下一个提示。
        text = prompt_multiline(t("menu.import_command_prompt"))
        if not text:
            return None
        return _run(
            "import",
            _ns(kind="command", text=text, name=None, model=None, dry_run=False, force=False),
        )
    path = prompt_text(t("menu.import_file_prompt"))
    if not path:
        return None
    return _run(
        "import",
        _ns(kind="file", path=path, name=None, model=None, dry_run=False, force=False),
    )


def _import_cookbook_flow() -> str | None:
    from ...errors import SglCliError
    from .import_cmds import _fetcher

    try:
        vendors = _fetcher().list_vendors()
    except SglCliError as exc:
        fail(exc.message)
        if exc.hint:
            info(exc.hint)
        pause()
        return None
    if not vendors:
        warn(t("menu.import_no_vendors"))
        pause()
        return None
    vendor = _pick(vendors, t("menu.import_pick_vendor"))
    if vendor is None:
        return None
    try:
        recipes = [
            recipe
            for recipe in _fetcher().list_recipes(vendor=vendor, include_features=False)
            if recipe.kind == "cookbook"
        ]
    except SglCliError as exc:
        fail(exc.message)
        pause()
        return None
    return _import_pick(recipes, title=t("menu.import_pick_recipe", vendor=vendor))


def _import_feature_flow() -> str | None:
    from ...errors import SglCliError
    from .import_cmds import _fetcher

    try:
        recipes = [
            recipe
            for recipe in _fetcher().list_recipes(include_features=True, vendor=None)
            if recipe.kind == "feature"
        ]
    except SglCliError as exc:
        fail(exc.message)
        pause()
        return None
    return _import_pick(recipes, title=t("menu.import_feature"))


def _import_pick(recipes: list[Any], *, title: str) -> str | None:
    if not recipes:
        warn(t("menu.import_no_recipes"))
        pause()
        return None
    labels = [f"{recipe.title or recipe.id}  [dim]{recipe.id}[/dim]" for recipe in recipes]
    picked = _pick(labels, title)
    if picked is None:
        return None
    recipe = recipes[labels.index(picked)]
    return _run(
        "import",
        _ns(kind="recipe", id=recipe.id, name=None, model=None, dry_run=False, force=False),
    )


# ---------------------------------------------------------------------- 参数表


def _schema_labels() -> list[str]:
    """参数表三项；表老到该重拉了，就在「同步」那项上多说一句。

    只在界面上标一下，**不自动跑同步**：那要 fork 一次 ``sglang serve --help``，
    这几秒该由用户自己决定什么时候花。
    """
    labels = [t("menu.schema_list"), t("menu.schema_show"), t("menu.schema_sync")]
    if get_schema_manager().is_stale():
        labels[2] = f"{labels[2]} {t('menu.schema_stale_tag')}"
    return labels


def _schema_flow() -> str | None:
    """参数表：看常用项 / 查单个参数 / 从本机 sglang 同步。"""
    labels = _schema_labels()
    picked = _pick(labels, t("menu.schema"))
    if picked is None:
        return None
    # 按序号比而不按文案比：「同步」那项可能带超期标记，比文案比不中就会走错分支。
    index = labels.index(picked) if picked in labels else -1
    if index == 0:
        return _run("schema", _ns(action="list", arg=None, limit=40, sglang=None))
    if index == 1:
        arg = prompt_text(t("menu.schema_arg"))
        if not arg:
            return None
        return _run("schema", _ns(action="show", arg=arg, limit=None, sglang=None))
    return _run("schema", _ns(action="sync", arg=None, limit=None, sglang=None))


# ------------------------------------------------------------------ 监控类流程


def _dashboard_flow() -> str | None:
    """多窗口实时看板。没在服务就先问要不要起一个。"""
    manager = get_server_manager()
    if not manager.running:
        info(t("menu.no_running_server"))
        if not confirm(t("menu.start_first")):
            # 不 pause：刚报完「没有运行中的服务」就再等一次回车，是重复打扰。
            return None
        _quick_serve_flow()
        if not manager.running:
            return None
    from .server_cmds import cmd_dashboard

    _capture(cmd_dashboard, _ns())
    pause()
    return None


def _running_servers_flow() -> str | None:
    """运行中的服务：挑一个 → 看日志 / 停掉。对应 vllm-cli 的 server monitor。"""
    while True:
        rows = _server_rows_or_none()
        if rows is None:
            return None
        labels = [_row_label(row) for row in rows] + [t("menu.list"), t("menu.serve")]
        picked = _pick(labels, t("menu.running_servers", count=len(rows)))
        if picked is None:
            return None
        if picked == t("menu.list"):
            return _list_flow()
        if picked == t("menu.serve"):
            return _quick_serve_flow()
        if _server_actions_flow(rows[labels.index(picked)]) == "quit":
            return "quit"


def _server_actions_flow(row: dict[str, Any]) -> str | None:
    """单个服务的动作清单。"""
    from .server_cmds import cmd_stop

    target = None if row.get("port") is None else str(row["port"])
    picked = _pick([t("menu.logs"), t("menu.stop")], _row_label(row))
    if picked is None:
        return None
    if picked == t("menu.logs"):
        _log_menu_flow(target)
        return None
    if not confirm(t("menu.confirm_stop", port=target if target else "?"), destructive=True):
        return None
    _capture(cmd_stop, _ns(target=target, all_servers=False))
    pause()
    return None


def _list_flow() -> str | None:
    from .server_cmds import cmd_list

    _capture(cmd_list, _ns(watch=False))
    pause()
    return None


#: 日志动作 → 读多少行；``None`` = 全文。对位 vllm-cli ``ui/log_viewer.py`` 的
#: ``options``（full / last_50 / last_100），后面两项在 :func:`_log_menu_flow` 里接。
_LOG_ACTIONS: tuple[tuple[str, int | None], ...] = (
    ("logs.opt_full", None),
    ("logs.opt_last_50", 50),
    ("logs.opt_last_100", 100),
)


def _log_menu_flow(target: str | None) -> None:
    """一个服务的日志动作 —— 对齐 vllm-cli 的 Log Options 屏。

    那边给五个动作：全文 / 最近 50 行 / 最近 100 行 / 外部编辑器打开 / 显示日志路径。
    我们以前是写死 200 行一把梭：想看全文的人只能退出菜单去敲 ``sgl logs -n``。
    """
    from .server_cmds import _latest_log, cmd_logs

    port = _as_int(target)
    labels = [t(key) for key, _ in _LOG_ACTIONS] + [t("logs.opt_editor"), t("logs.opt_path")]
    picked = _pick(labels, t("menu.logs"))
    if picked is None:
        return
    index = labels.index(picked)

    if picked == t("logs.opt_path"):
        path = _latest_log(port)
        plain(str(path) if path is not None else t("logs.not_found", port=target or "*"))
        pause()
        return
    if picked == t("logs.opt_editor"):
        path = _latest_log(port)
        if path is None:
            warn(t("logs.not_found", port=target or "*"))
        else:
            _open_editor(path)
        pause()
        return
    _capture(cmd_logs, _ns(port=port, lines=_LOG_ACTIONS[index][1]))
    pause()


def _open_editor(path: Path) -> None:
    """把日志交给 ``$EDITOR``。编辑器不存在只警告，不把菜单崩掉。"""
    editor = os.environ.get("EDITOR") or "nano"
    try:
        subprocess.run([editor, str(path)], check=False)
    except OSError as exc:
        warn(t("logs.editor_failed", editor=editor, error=exc))


def _as_int(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------ 管理类流程


def _profiles_flow() -> str | None:
    """档位管理：列表 → 详情 / 改参数 / 复制 / 删除 / 新建。

    「改参数」是这个屏存在的理由：不用去记 ``sgl profile create … --set a=b``，
    选中一个档位就能把它的参数打开改完存回去（参数表同源于启动用的那一份）。
    """
    from .config_cmds import cmd_profile

    while True:
        profiles = get_config().list_profiles()
        if not profiles:
            info(t("profile.empty"))
            pause()
            return None
        names = [p.name for p in profiles]
        picked = _pick(names + [t("menu.profile_new")], t("menu.pick_profile"))
        if picked is None:
            return None
        if picked == t("menu.profile_new"):
            _profile_create()
            continue
        _capture(
            cmd_profile,
            _ns(action="show", name=picked, overrides=[], model=None, description=None),
        )
        pause()
        _profile_actions(picked)


def _profile_actions(name: str) -> None:
    """选中一个档位之后能对它做什么。

    含「直接启动」：管理屏里看中哪个就该就地起，不该还得人绕回主菜单重选。
    """
    labels = [
        t("menu.profile_launch"),
        t("menu.profile_edit_args"),
        t("menu.profile_edit_env"),
        t("menu.profile_set_model"),
        t("menu.profile_duplicate"),
        t("menu.profile_delete"),
    ]
    picked = _pick(labels, t("menu.profile_actions", name=name))
    if picked == t("menu.profile_launch"):
        _profile_launch(name)
    elif picked == t("menu.profile_edit_args"):
        _profile_edit_arguments(name)
    elif picked == t("menu.profile_edit_env"):
        _profile_edit_environment(name)
    elif picked == t("menu.profile_set_model"):
        _profile_set_model(name)
    elif picked == t("menu.profile_duplicate"):
        _profile_duplicate(name)
    elif picked == t("menu.profile_delete"):
        _profile_delete(name)


def _profile_launch(name: str) -> None:
    """从管理屏启动一个档位：与「档位启动」走同一个 :func:`_launch_profile`。"""
    config = get_config()
    profile = config.get_profile(name)
    if profile is None:
        warn(t("profile.not_found", name=name))
        return
    model = _ensure_profile_model(profile, config)
    if not model:
        return
    _launch_profile(profile, model)


def _changes_summary(added: list[str], removed: list[str], changed: list[str]) -> str:
    """把「这次表单到底改了什么」说成人话。删掉的东西必须**点名**：
    用户的原话是「取消设置后状态没变化」—— 摘要里看不见删除发生过的证据。"""
    parts = []
    for key, flags in (
        ("menu.changes_added", added),
        ("menu.changes_removed", removed),
        ("menu.changes_changed", changed),
    ):
        if flags:
            shown = "、".join(flags[:6])
            if len(flags) > 6:
                shown += t("menu.changes_more", count=len(flags) - 6)
            parts.append(t(key, flags=shown))
    return t("menu.changes_join").join(parts)


def _profile_edit_arguments(name: str) -> None:
    """改一个档位的参数：表单编辑 → 回显命令 → 确认才落盘。"""
    from ...ui.argform import browse_arguments

    config = get_config()
    profile = config.get_profile(name)
    if profile is None:
        warn(t("profile.not_found", name=name))
        return
    original = dict(profile.arguments)
    edited = browse_arguments(
        original,
        title=t("menu.profile_edit_args") + f" · {name}",
        exclude=["--model-path"],
    )
    if edited is None:
        return  # Ctrl-C：档位的参数一个也不动
    removed = sorted(set(original) - set(edited))
    added = sorted(set(edited) - set(original))
    changed = sorted(k for k in edited if k in original and edited[k] != original[k])
    if not (added or removed or changed):
        info(t("menu.profile_unchanged"))
        return
    _show_argv(
        profile.model_path,
        edited,
        host=None,
        port=None,
        environment=_profile_environment(profile),
    )
    # 改动点名给出来再问保存。确认按「存」为默认（[Y/n]）：空回车丢掉刚才
    # 删的参数，比多按一次回车恶劣得多。
    info(t("menu.changes_intro", summary=_changes_summary(added, removed, changed)))
    if not confirm(t("menu.confirm_save_profile"), destructive=False, default=True):
        return
    was_builtin = bool(getattr(profile, "builtin", False))
    profile.arguments = edited
    config.save_profile(profile)
    success(
        t("profile.forked_builtin", name=name) if was_builtin else t("profile.saved", name=name)
    )
    pause()


def _profile_edit_environment(name: str) -> None:
    """改一个档位的环境变量（官方配方里的 ``SGLANG_OPT_*`` 开关）。"""
    from ...ui.argform import browse_environment

    config = get_config()
    profile = config.get_profile(name)
    if profile is None:
        warn(t("profile.not_found", name=name))
        return
    edited = browse_environment(
        dict(getattr(profile, "environment", {}) or {}),
        title=t("menu.profile_edit_env") + f" · {name}",
    )
    if edited is None:
        return  # Ctrl-C：一个也不动
    was_builtin = bool(getattr(profile, "builtin", False))
    profile.environment = edited
    config.save_profile(profile)
    success(
        t("profile.forked_builtin", name=name) if was_builtin else t("profile.saved", name=name)
    )
    pause()


def _profile_set_model(name: str) -> None:
    """给档位绑定模型（内置档位在这一步变成可直接启动的用户档位）。"""
    config = get_config()
    profile = config.get_profile(name)
    if profile is None:
        warn(t("profile.not_found", name=name))
        return
    model = _pick_model(profile.model_path or _recent_model())
    if not model:
        return
    was_builtin = bool(getattr(profile, "builtin", False))
    profile.model_path = model
    config.save_profile(profile)
    success(
        t("profile.forked_builtin", name=name) if was_builtin else t("profile.saved", name=name)
    )
    pause()


def _collect_environment() -> dict[str, str]:
    """逐行收 ``KEY=VALUE``；空行结束。Ctrl-C 当作不要了。"""
    from ...ui.argform import browse_environment

    return browse_environment({}, title=t("menu.profile_env_title")) or {}


def _profile_create() -> None:
    """新建档位：名字 + 模型（选择器）→ 推荐参数 → 表单微调 → 环境变量。"""
    from ...config.profiles import Profile
    from ...ui.argform import browse_arguments

    name = prompt_text(t("menu.profile_name"))
    if not name:
        return
    model = _pick_model(_recent_model())
    if not model:
        return
    arguments = _offer_recommendation(model)
    if confirm(t("menu.profile_ask_args"), destructive=False):
        picked = browse_arguments(arguments, title=t("menu.profile_edit_args"))
        if picked is None:
            return
        arguments = picked
    environment: dict[str, str] = {}
    if confirm(t("menu.profile_ask_env"), destructive=False):
        environment = _collect_environment()
    profile = Profile(
        name=name,
        model_path=model,
        arguments=arguments,
        environment=environment,
    )
    get_config().save_profile(profile)
    _show_argv(model, arguments, host=None, port=None, environment=environment)
    success(t("profile.created", name=name))
    pause()


def _profile_duplicate(name: str) -> None:
    """复制一份档位：拿现成的改比从零建快。"""
    from ...config.profiles import Profile

    config = get_config()
    profile = config.get_profile(name)
    if profile is None:
        warn(t("profile.not_found", name=name))
        return
    taken = {p.name for p in config.list_profiles()}
    base = f"{name} {t('menu.copy_suffix')}"
    candidate = base
    index = 2
    while candidate in taken:
        candidate = f"{base}-{index}"
        index += 1
    config.save_profile(
        Profile(
            name=candidate,
            model_path=profile.model_path,
            arguments=dict(profile.arguments),
            environment=dict(getattr(profile, "environment", {}) or {}),
            description=profile.description,
        )
    )
    success(t("profile.duplicated", name=candidate))
    pause()


def _profile_delete(name: str) -> None:
    """删档位。内置档位删了会退回内置默认，不是删数据，所以提醒说清楚。"""
    config = get_config()
    if not confirm(t("menu.confirm_delete_profile", name=name), destructive=True):
        return
    if config.delete_profile(name):
        success(t("profile.deleted", name=name))
    else:
        warn(t("profile.not_found", name=name))
    pause()


def _model_flow() -> str | None:
    """模型管理：本地清单 / 扫目录 / 删除最近记录。"""
    from .config_cmds import cmd_model

    while True:
        picked = _pick(
            [
                t("model.recent_title"),
                t("model.scan_title", directory="…"),
                t("menu.model_remove"),
            ],
            t("menu.model_mgmt"),
        )
        if picked is None:
            return None
        if picked == t("model.recent_title"):
            _capture(cmd_model, _ns(action="list", directory=None, name=None, limit=None))
        elif picked == t("menu.model_remove"):
            name = prompt_text(t("menu.model_remove_prompt"))
            if not name:
                continue
            _capture(cmd_model, _ns(action="rm", directory=None, name=name, limit=None))
        else:
            directory = prompt_text(t("model.cache_dir"))
            if not directory:
                continue
            _capture(cmd_model, _ns(action="scan", directory=directory, name=None, limit=None))
        pause()


def _system_flow() -> str | None:
    """系统信息：概览 / GPU 明细 / 环境体检 / 参数表。体检从主菜单挪了进来 —— 它属于"看机器"。"""
    labels = [
        t("system.title"),
        t("system.gpu_title"),
        t("menu.doctor"),
        t("menu.schema"),
    ]
    picked = _pick(labels, t("menu.system_info"))
    if picked is None:
        return None
    if picked == t("menu.schema"):
        return _schema_flow()
    action = {
        t("system.title"): "info",
        t("system.gpu_title"): "gpu",
        t("menu.doctor"): "doctor",
    }[picked]
    return _run("system", _ns(action=action))


# ------------------------------------------------------------------ 设置屏

#: ``(文案键, 配置路径, 类型)``。类型决定怎么问、怎么显示当前值。
_SETTINGS_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("settings.default_host", "server.defaults.host", "text"),
    ("settings.default_port", "server.defaults.port", "int"),
    ("settings.sglang_binary", "sglang.binary", "text"),
    ("settings.auto_metrics", "server.auto_enable_metrics", "bool"),
    ("settings.confirm_delete", "ui.confirm_delete", "bool"),
    ("settings.layout", "ui.dashboard.layout", "layout"),
    ("settings.refresh_ms_prompt", "ui.dashboard.refresh_ms", "int"),
    ("settings.show_gpu", "ui.dashboard.show_gpu", "bool"),
    ("settings.language", "ui.language", "language"),
)

#: 布局候选直接拿看板预设表：菜单里能选的名字永远等于 ``dashboard --layout`` 认的名字。
#: 自己拄一份是漂移温床 —— 选出一个 registry 不认识的布局比选不出来更糟。
_LAYOUTS: tuple[str, ...] = tuple(LAYOUT_PRESETS)


def _settings_flow() -> str | None:
    """设置：选中一项就地改，改完回列表，直到返回。

    和 vllm-cli 的 Settings 屏同一语义：写的是配置目录里的 ``config.yaml``
    （具体路径用 ``sgl config path`` 看，别往文案里写死），
    下次 ``sgl serve`` 直接生效，不是只对这一轮有效。
    """
    config = get_config()
    while True:
        labels = [
            f"{t(key)}  ·  {_current(config, path, kind)}" for key, path, kind in _SETTINGS_ITEMS
        ]
        labels.append(t("settings.reset"))
        picked = _pick(labels, t("settings.title"))
        if picked is None:
            return None
        if picked == t("settings.reset"):
            # 确认文案里带真路径：以前写死过 ~/.sgl/config.json，而默认目录其实是
            # ``~/.config/sgl-cli`` —— 让人对着一个不存在的文件去确认“清空配置”很坑。
            if confirm(t("settings.reset_confirm", path=config.config_dir), destructive=True):
                _run("config", _ns(action="reset", key=None, value=None))
            continue
        index = labels.index(picked)
        key, path, kind = _SETTINGS_ITEMS[index]
        _edit_setting(config, key, path, kind)


def _current(config: Any, path: str, kind: str) -> str:
    if path == "sglang.binary":
        # 这项的“当前值”不是配置字串而是**实际会执行的文件**：没配置时显发现
        # 到的绝对路径 + 「自动发现」标注，别显示成「未设置」让人以为必须手填
        resolver = getattr(config, "get_sglang_binary", None)
        binary = str(resolver()) if callable(resolver) else str(config.get(path) or "")
        if not binary:
            return t("common.na")
        auto_probe = getattr(config, "sglang_binary_is_auto", None)
        is_auto = bool(auto_probe()) if callable(auto_probe) else False
        tag = t("settings.value_auto") if is_auto else t("settings.value_manual")
        return f"{binary} · {tag}"
    value = config.get(path)
    if kind == "bool":
        return t("common.yes") if bool(value) else t("common.no")
    if value in (None, ""):
        return t("common.na")
    return str(value)


def _edit_setting(config: Any, key: str, path: str, kind: str) -> None:
    """改一项设置。

    提示语用 ``t(key)`` 的译文，**不用配置键名**：曾经这里拿 ``path`` 末段当 label，
    中文界面里就溜出了 ``refresh_ms`` / ``auto_enable_metrics`` 这种蛇形英文。
    回车空输入不改任何东西（``prompt_text`` 空输入返回 ``None``）。
    """
    label = t(key)
    if kind == "language":
        _lang_flow()
        return
    if kind == "bool":
        current = bool(config.get(path, True))
        answer = confirm(f"{label} = {t('common.yes') if current else t('common.no')} ?")
        if answer != current:
            config.set(path, answer)
            info(t("settings.saved"))
        return
    if kind == "layout":
        picked = _pick(list(_LAYOUTS), t("settings.layout"), default=str(config.get(path) or "ops"))
        if picked:
            config.set(path, picked)
            info(t("settings.saved"))
        return

    raw = prompt_text(label, default=str(config.get(path) or ""))
    if raw is None or not raw.strip():
        return
    raw = raw.strip()
    if kind == "int":
        try:
            number = int(raw)
        except ValueError:
            warn(t("common.invalid_number", value=raw))
            return
        config.set(path, number)
    else:
        config.set(path, raw)
    info(t("settings.saved"))


def _lang_flow() -> str | None:
    from .system_cmds import cmd_lang

    _capture(cmd_lang, _ns(action="list", code=None))
    code = prompt_text(t("menu.lang_prompt"))
    if code:
        _capture(cmd_lang, _ns(action="set", code=code))
    pause()
    return None


# ------------------------------------------------------------------ 分发表

_FLOWS: dict[str, Callable[[], str | None]] = {
    "quick_serve": _quick_serve_flow,
    "profile_serve": _profile_serve_flow,
    "profiles": _profiles_flow,
    "custom_config": _custom_config_flow,
    "import_recipes": _import_flow,
    "dashboard": _dashboard_flow,
    "running_servers": _running_servers_flow,
    "model_mgmt": _model_flow,
    "system_info": _system_flow,
    "settings": _settings_flow,
}
