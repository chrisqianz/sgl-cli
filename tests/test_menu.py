"""主菜单的单元测试。

这里测的不是"inquirer 能不能点"（那归 ``scripts/check_menu_pty.py``，真 pty 才算数），
而是**菜单的形状不会悄悄跑偏**：

* 菜单项 ↔ 分发表 ↔ 语言包，三者必须对齐（少一个就是"点了没反应"或 KeyError）；
* 显示文本对不上动作键时宁可不选，也不能蒙一个；
* 设置屏的布局名要和看板注册表一致，否则用户能选出一个不存在的布局；
* 「返回」和 Ctrl-C 一律收敛成 ``None``，调用方只判一种情况。

这些都是改菜单时最容易漏的连锁改动，报错点离改动点很远，所以钉成测试。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from sgl_cli.cli.commands import menu
from sgl_cli.i18n import t
from sgl_cli.ui.dashboard.app import LAYOUT_PRESETS

LOCALES = Path(menu.__file__).resolve().parents[2] / "i18n" / "locales"


def _load(code: str) -> dict[str, Any]:
    return json.loads((LOCALES / f"{code}.json").read_text(encoding="utf-8"))


def _has(dotted: str, data: dict[str, Any]) -> bool:
    section, _, key = dotted.partition(".")
    return key in data.get(section, {})


# ------------------------------------------------------------- 形状：表要自洽


def test_every_menu_item_has_a_flow() -> None:
    """菜单项都要有对应流程；``quit`` 是唯一例外（由主循环自己处理）。"""
    actions = [action for action, _key in menu._MENU_ITEMS]
    assert "quit" not in menu._FLOWS
    for action in actions:
        if action == "quit":
            continue
        assert action in menu._FLOWS, f"{action} 在菜单里但没接流程"
    # 反过来也不能有"菜单里根本进不去"的幽灵流程；``running_servers`` 是条件项，
    # 只在有活跃服务时插到菜单顶部，所以它不在 ``_MENU_ITEMS`` 里。
    assert set(menu._FLOWS) <= set(actions) | {"running_servers"}


def test_menu_labels_exist_in_both_locales() -> None:
    """每条菜单文案在 zh / en 里都得有，缺一条就是切语言时裸键。"""
    zh, en = _load("zh"), _load("en")
    for _action, key in menu._MENU_ITEMS:
        assert _has(key, zh), f"zh 缺 {key}"
        assert _has(key, en), f"en 缺 {key}"


def test_settings_items_are_translated_and_typed() -> None:
    """设置项文案双语齐全，类型只能是已支持的四种之一。"""
    zh, en = _load("zh"), _load("en")
    assert menu._SETTINGS_ITEMS, "设置屏不能是空的"
    for key, _path, kind in menu._SETTINGS_ITEMS:
        assert _has(key, zh) and _has(key, en), f"设置项 {key} 缺译文"
        assert kind in {"text", "int", "bool", "layout", "language"}, f"{key} 类型未知：{kind}"


def test_layout_choices_match_registry() -> None:
    """设置里的布局候选必须和看板预设表一模一样。

    这一条现在由 ``menu._LAYOUTS = tuple(LAYOUT_PRESETS)`` 保证；测试留着是为了
    有人图省事把候选写回字面量时能当场红：菜单能选出一个 dashboard 不认识的
    布局，用户只会觉得"设置坏了"。
    """
    assert set(menu._LAYOUTS) == set(LAYOUT_PRESETS)


# ------------------------------------------------------------- 选择：返回什么


def test_main_menu_lists_every_item_without_server(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_prompt(key: str, message: str, choices: Any, **_kw: Any) -> str:
        seen["key"] = key
        seen["choices"] = list(choices)

        return t(dict(zip([a for a, _k in menu._MENU_ITEMS], choices, strict=True))["quit"])

    monkeypatch.setattr(menu, "unified_prompt", fake_prompt)
    monkeypatch.setattr(menu, "_running_servers", lambda: [])

    assert menu._main_menu_choice() == "quit"
    assert seen["key"] == "action"  # 与 vllm-cli 一致：统一 prompt key
    assert len(seen["choices"]) == len(menu._MENU_ITEMS)


def test_running_server_row_is_added_first_and_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, list[str]] = {}

    def fake_prompt(_key: str, _message: str, choices: Any, **_kw: Any) -> str:
        captured["choices"] = list(choices)
        return choices[0]

    monkeypatch.setattr(menu, "unified_prompt", fake_prompt)
    monkeypatch.setattr(menu, "_running_servers", lambda: [{"port": 30000}, {"port": 30001}])

    assert menu._main_menu_choice() == "running_servers"
    assert t("menu.running_servers", count=2) in captured["choices"][0]
    assert "2" in captured["choices"][0]  # 数量真的显示出来（对齐 "Monitor Active Servers (n)"）


def test_unmatched_selection_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """显示文本没对上任何动作键：返回 None 当退出，绝不随机挑一个流程执行。"""
    monkeypatch.setattr(menu, "unified_prompt", lambda *_a, **_kw: "🤨 这不是菜单里的东西")
    monkeypatch.setattr(menu, "_running_servers", lambda: [])
    assert menu._main_menu_choice() is None


def test_pick_collapses_back_and_cancel_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    from sgl_cli.ui.navigation import BACK

    monkeypatch.setattr(menu, "unified_prompt", lambda *_a, **_kw: BACK)
    assert menu._pick(["a"], "m") is None
    monkeypatch.setattr(menu, "unified_prompt", lambda *_a, **_kw: None)
    assert menu._pick(["a"], "m") is None
    monkeypatch.setattr(menu, "unified_prompt", lambda *_a, **_kw: "a")
    assert menu._pick(["a"], "m") == "a"


def test_cmd_menu_exits_on_quit(monkeypatch: pytest.MonkeyPatch) -> None:
    said: list[str] = []
    monkeypatch.setattr(menu, "show_welcome", lambda *_a: None)
    monkeypatch.setattr(menu, "_main_menu_choice", lambda: "quit")
    monkeypatch.setattr(menu, "console_bye", lambda: said.append("bye"))

    assert menu.cmd_menu(menu._ns()) == 0
    assert said == ["bye"]


def test_cmd_menu_runs_flow_and_keeps_looping(monkeypatch: pytest.MonkeyPatch) -> None:
    """选一项 → 跑流程 → 回主菜单；再选退出才结束。"""
    picks = iter(["settings", "quit"])
    ran: list[str] = []
    monkeypatch.setattr(menu, "show_welcome", lambda *_a: None)
    monkeypatch.setattr(menu, "_main_menu_choice", lambda: next(picks))
    monkeypatch.setattr(menu, "console_bye", lambda: None)
    # 改表项而不是模块属性：``_FLOWS`` 存的是函数引用，patch 名字换不掉它
    monkeypatch.setitem(menu._FLOWS, "settings", lambda: ran.append("settings") or None)

    assert menu.cmd_menu(menu._ns()) == 0
    assert ran == ["settings"]


# ------------------------------------------------------------- 输入解析


def test_collect_overrides_stops_on_blank_and_skips_junk(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = iter(["mem_fraction_static=0.85", "不合法的一行", "tp_size=2", ""])
    warned: list[str] = []
    monkeypatch.setattr(menu, "prompt_text", lambda *_a, **_kw: next(answers))
    monkeypatch.setattr(menu, "warn", lambda msg: warned.append(msg))

    assert menu._collect_overrides() == ["mem_fraction_static=0.85", "tp_size=2"]
    assert warned, "格式不对至少要吭一声"


def test_collect_overrides_cancel_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """一项都没收下时取消就是取消，别回一个空列表当成"确认无参数启动"。"""
    monkeypatch.setattr(menu, "prompt_text", lambda *_a, **_kw: None)
    assert menu._collect_overrides() is None


def test_running_servers_swallows_probe_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """探测服务失败不能掀翻主菜单 —— 主页面还得让人进得去设置和系统信息。"""
    from sgl_cli.cli.commands import server_cmds

    def boom(_manager: Any) -> list[dict[str, Any]]:
        raise RuntimeError("端口探测炸了")

    monkeypatch.setattr(server_cmds, "_collect_rows", boom)
    assert menu._running_servers() == []


# ------------------------------------------------------------- 设置屏取值


class _Cfg:
    def __init__(self, values: dict[str, Any]) -> None:
        self._values = values

    def get(self, path: str, default: Any = None) -> Any:
        return self._values.get(path, default)


def test_current_renders_bool_and_missing_as_words() -> None:
    cfg = _Cfg({"server.auto_enable_metrics": True, "ui.dashboard.layout": "ops"})
    assert menu._current(cfg, "server.auto_enable_metrics", "bool") == t("common.yes")
    assert menu._current(cfg, "ui.confirm_delete", "bool") == t("common.no")
    assert menu._current(cfg, "sglang.binary", "text") == t("common.na")
    assert menu._current(cfg, "ui.dashboard.layout", "layout") == "ops"


def test_ask_port_falls_back_on_junk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(menu, "prompt_text", lambda *_a, **_kw: "not-a-port")
    monkeypatch.setattr(menu, "warn", lambda *_a: None)
    # 有默认值：回到默认，不能让一个错字把启动端口弄没
    assert menu._ask_port(30000) == 30000
    # 没默认值也不能返回 None：cmd_start 拿到 None 会直接报错
    assert menu._ask_port(None) == 30000
    monkeypatch.setattr(menu, "prompt_text", lambda *_a, **_kw: None)
    assert menu._ask_port(8080) == 8080


def test_reset_confirm_shows_real_config_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """“恢复默认配置”的确认必须带上真目录。

    以前这句写死了 ``~/.sgl/config.json``，而默认目录其实是 ``~/.config/sgl-cli``：
    让人对着一个不存在的文件去确认“清空全部配置”，空手回车就真清了。
    """
    asked: list[str] = []
    picks = iter([t("settings.reset"), None])

    class _Cfg:
        config_dir = Path("/tmp/sgl-config-dir")

        def get(self, _path: str, default: Any = None) -> Any:
            return default

    monkeypatch.setattr(menu, "get_config", lambda: _Cfg())
    monkeypatch.setattr(menu, "_pick", lambda _labels, _message: next(picks))
    monkeypatch.setattr(menu, "confirm", lambda msg, **_kw: asked.append(msg) or False)

    assert menu._settings_flow() is None
    assert asked and "/tmp/sgl-config-dir" in asked[0]
    assert ".sgl/" not in asked[0]


# ------------------------------------------------------------ 日志动作屏


def test_log_action_keys_exist_in_both_locales() -> None:
    """日志屏的选项名是表里的字符串，审计查不到动态 ``t(key)``，这里铉住。"""
    zh, en = _load("zh"), _load("en")
    keys = [key for key, _lines in menu._LOG_ACTIONS] + [
        "logs.opt_editor",
        "logs.opt_path",
        "logs.editor_failed",
    ]
    for key in keys:
        assert _has(key, zh), f"zh 缺 {key}"
        assert _has(key, en), f"en 缺 {key}"


def _stub_log_flow(monkeypatch: pytest.MonkeyPatch, choice: str) -> dict[str, list[Any]]:
    """把日志屏的输出去掉，只留“选了哪项 → 传给 cmd_logs 什么”。"""
    from sgl_cli.cli.commands import server_cmds

    captured: dict[str, list[Any]] = {"ns": [], "text": []}
    monkeypatch.setattr(menu, "unified_prompt", lambda *_a, **_kw: choice)
    monkeypatch.setattr(menu, "_capture", lambda _fn, ns: captured["ns"].append(ns))
    monkeypatch.setattr(menu, "pause", lambda *_a: None)
    monkeypatch.setattr(menu, "plain", lambda msg: captured["text"].append(msg))
    monkeypatch.setattr(menu, "warn", lambda *_a: None)
    monkeypatch.setattr(server_cmds, "_latest_log", lambda port: Path("/tmp/sglang-30000-x.log"))
    return captured


@pytest.mark.parametrize(
    ("label_key", "expected_lines"),
    [("logs.opt_full", None), ("logs.opt_last_50", 50), ("logs.opt_last_100", 100)],
)
def test_log_menu_passes_chosen_tail_to_logs(
    monkeypatch: pytest.MonkeyPatch, label_key: str, expected_lines: int | None
) -> None:
    """全文→ None（读整文件），最近 N 行→ N，并且端口真递下去了。"""
    captured = _stub_log_flow(monkeypatch, t(label_key))
    menu._log_menu_flow("30000")
    assert [ns.lines for ns in captured["ns"]] == [expected_lines]
    assert captured["ns"][0].port == 30000


def test_log_menu_path_option_prints_path_not_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _stub_log_flow(monkeypatch, t("logs.opt_path"))
    menu._log_menu_flow("30000")
    assert captured["ns"] == []  # 看路径不该把日志拉一遍
    assert captured["text"] == ["/tmp/sglang-30000-x.log"]


def test_log_menu_back_does_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    from sgl_cli.ui.navigation import BACK

    captured = _stub_log_flow(monkeypatch, BACK)
    menu._log_menu_flow("30000")
    assert captured["ns"] == [] and captured["text"] == []


def test_open_editor_reports_failure_without_crashing(monkeypatch: pytest.MonkeyPatch) -> None:
    warned: list[str] = []
    monkeypatch.setattr(menu, "warn", lambda msg: warned.append(msg))
    monkeypatch.setattr(menu.os, "environ", {"EDITOR": "/definitely/not/here"})

    def boom(*_a: Any, **_kw: Any) -> Any:
        raise OSError("No such file or directory")

    monkeypatch.setattr(menu.subprocess, "run", boom)
    menu._open_editor(Path("/tmp/x.log"))  # 不该抛
    assert warned and "/definitely/not/here" in warned[0]


# --------------------------------------------------------- 档位（配置文件）屏


def test_profiles_screen_is_a_top_level_item() -> None:
    """配置文件（档位）管理必须是主菜单一项。

    它原来只挂在「档位启动」的子屏里 —— 想改个档位得先假装要启动，
    等于没有这个功能。
    """
    actions = [action for action, _key in menu._MENU_ITEMS]
    assert "profiles" in actions
    assert actions.index("profiles") == actions.index("profile_serve") + 1
    assert menu._FLOWS["profiles"] is menu._profiles_flow


def test_profile_actions_start_with_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    """看中的档位就地就能起，别让人绕回主菜单重选一遍。"""
    seen: dict[str, Any] = {}
    launched: list[str] = []

    def fake_pick(items: list[str], _message: str, **_kw: Any) -> str:
        seen["items"] = list(items)
        return t("menu.profile_launch")

    monkeypatch.setattr(menu, "_pick", fake_pick)
    monkeypatch.setattr(menu, "_profile_launch", lambda name: launched.append(name))

    menu._profile_actions("MoE DeepSeek")
    assert seen["items"][0] == t("menu.profile_launch")
    assert launched == ["MoE DeepSeek"]


class _Profile:
    def __init__(self, name: str) -> None:
        self.name = name
        self.model_path = "/models/Kimi-K2"
        self.arguments = {"--tp-size": 8}
        self.builtin = False


class _ProfileConfig:
    def __init__(self, profile: _Profile | None) -> None:
        self._profile = profile

    def get_profile(self, name: str) -> _Profile | None:
        return self._profile if self._profile and name == self._profile.name else None

    def list_profiles(self) -> list[_Profile]:
        return [self._profile] if self._profile else []


class _Manager:
    class _Conf:
        @staticmethod
        def get_server_defaults() -> dict[str, Any]:
            return {"host": "0.0.0.0", "port": 30000}

    config = _Conf()


def _patch_launch(monkeypatch: pytest.MonkeyPatch, *, confirmed: bool) -> dict[str, Any]:
    trail: dict[str, Any] = {"shown": [], "ran": []}
    profile = _Profile("k2")
    trail["profile"] = profile
    monkeypatch.setattr(menu, "get_config", lambda: _ProfileConfig(profile))
    monkeypatch.setattr(menu, "get_server_manager", lambda: _Manager())
    monkeypatch.setattr(menu, "_ask_port", lambda _default: 30001)
    monkeypatch.setattr(menu, "_show_argv", lambda *a, **k: trail["shown"].append((a, k)))
    monkeypatch.setattr(menu, "confirm", lambda *_a, **_k: confirmed)
    monkeypatch.setattr(menu, "_run", lambda cmd, ns: trail["ran"].append((cmd, ns)))
    return trail


def test_profile_launch_shows_the_command_then_serves(monkeypatch: pytest.MonkeyPatch) -> None:
    trail = _patch_launch(monkeypatch, confirmed=True)

    menu._profile_launch("k2")
    assert trail["shown"], "启动前必须回显那一命令"
    assert [cmd for cmd, _ns in trail["ran"]] == ["serve"]
    ns = trail["ran"][0][1]
    assert (ns.profile, ns.port, ns.model) == ("k2", 30001, None)


def test_profile_launch_does_not_serve_when_unconfirmed(monkeypatch: pytest.MonkeyPatch) -> None:
    trail = _patch_launch(monkeypatch, confirmed=False)

    menu._profile_launch("k2")
    assert trail["shown"] and not trail["ran"]


def test_profile_launch_missing_profile_warns_and_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warned: list[str] = []
    monkeypatch.setattr(menu, "get_config", lambda: _ProfileConfig(None))
    monkeypatch.setattr(menu, "warn", lambda msg: warned.append(msg))

    menu._profile_launch("没了")
    assert warned and t("profile.not_found", name="没了") in warned[0]


def test_profile_launch_asks_this_machine_before_guessing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """空档位：先问这台机器跑起来过的那组参数，问到了就不该再去推算。"""
    trail = _patch_launch(monkeypatch, confirmed=True)
    trail["profile"].arguments = {}
    monkeypatch.setattr(menu, "_note_last_failure", lambda *_a: None)
    asked: list[str] = []
    monkeypatch.setattr(
        menu, "_offer_last_run", lambda *_a, **_k: asked.append("last") or {"--tp-size": 8}
    )
    monkeypatch.setattr(
        menu, "_offer_recommendation", lambda *_a, **_k: asked.append("guess") or {"--tp-size": 4}
    )

    menu._profile_launch("k2")
    assert asked == ["last"], "已经问过事实就不该再问推算"
    assert trail["ran"][0][1].overrides == ["--tp-size=8"]


def test_profile_launch_falls_back_to_guess_without_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """空档位 + 这台机器没记录 → 至少还有推算（与「快速启动」同一套顺序）。"""
    trail = _patch_launch(monkeypatch, confirmed=True)
    trail["profile"].arguments = {}
    monkeypatch.setattr(menu, "_note_last_failure", lambda *_a: None)
    asked: list[str] = []
    monkeypatch.setattr(menu, "_offer_last_run", lambda *_a, **_k: asked.append("last") or {})
    monkeypatch.setattr(
        menu, "_offer_recommendation", lambda *_a, **_k: asked.append("guess") or {"--tp-size": 4}
    )

    menu._profile_launch("k2")
    assert asked == ["last", "guess"], "没有事实可问时才轮到推算"
    assert trail["ran"][0][1].overrides == ["--tp-size=4"]


def test_profile_launch_never_overrides_arguments_the_profile_carries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """档位自己写了参数 → 不去问事实也不推算，那是用户自己的决定。"""
    trail = _patch_launch(monkeypatch, confirmed=True)
    monkeypatch.setattr(menu, "_note_last_failure", lambda *_a: None)
    monkeypatch.setattr(
        menu, "_offer_last_run", lambda *_a, **_k: pytest.fail("档位带参数就不该问")
    )
    monkeypatch.setattr(
        menu, "_offer_recommendation", lambda *_a, **_k: pytest.fail("档位带参数就不该推算")
    )

    menu._profile_launch("k2")
    assert trail["ran"][0][1].overrides == []


# --------------------------------------------------------------- 模型选择器


def test_model_picker_lists_candidates_then_scan_and_manual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """候选摆出来点，不让人背路径；扫描和手输仍在同一屏兜底。"""
    seen: dict[str, Any] = {}

    def fake_pick(items: list[str], _message: str, **_kw: Any) -> str:
        seen["items"] = list(items)
        return items[0]

    monkeypatch.setattr(menu, "_model_candidates", lambda: ["/models/Qwen"])
    monkeypatch.setattr(menu, "_pick", fake_pick)

    assert menu._pick_model() == "/models/Qwen"
    assert seen["items"] == ["/models/Qwen", t("menu.model_scan"), t("menu.model_manual")]


def test_model_picker_manual_falls_back_to_free_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(menu, "_model_candidates", lambda: [])
    monkeypatch.setattr(menu, "_pick", lambda items, _m, **_kw: t("menu.model_manual"))
    asked: list[Any] = []
    monkeypatch.setattr(menu, "_ask_model", lambda default=None: asked.append(default) or "/m/hand")

    assert menu._pick_model("/m/default") == "/m/hand"
    assert asked == ["/m/default"]


def test_model_picker_scan_returns_the_picked_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """``model scan`` 扫到的东西直接能选 —— 以前还得自己把路径抄一遍。"""
    from sgl_cli.cli.commands import config_cmds

    answers = iter([t("menu.model_scan"), "Qwen3  ·  /hf/Qwen3"])
    monkeypatch.setattr(menu, "_model_candidates", lambda: [])
    monkeypatch.setattr(menu, "_pick", lambda items, _m, **_kw: next(answers))
    monkeypatch.setattr(config_cmds, "_scan_models", lambda directory: {"Qwen3": "/hf/Qwen3"})

    assert menu._pick_model() == "/hf/Qwen3"


# --------------------------------------------------------------- 推荐参数


def _patch_quick(monkeypatch: pytest.MonkeyPatch, answers: list[bool]) -> dict[str, Any]:
    trail: dict[str, Any] = {"shown": [], "ran": []}
    monkeypatch.setattr(menu, "get_server_manager", lambda: _Manager())
    monkeypatch.setattr(menu, "_recent_model", lambda: None)
    monkeypatch.setattr(menu, "_pick_model", lambda _default=None: "/models/Qwen2.5-7B")
    monkeypatch.setattr(menu, "_ask_port", lambda _default: 30001)
    monkeypatch.setattr(menu, "_show_argv", lambda *a, **k: trail["shown"].append((a, k)))
    # 这几条测的是「推荐那一档」，把「这台机器上跑通过的」挡在外面：
    # 后者要读真实配置目录，留着会让测试跟着开发机上跑没跑过服务而变绿变红。
    monkeypatch.setattr(menu, "_offer_last_run", lambda *_a, **_k: {})
    queue = iter(answers)
    monkeypatch.setattr(menu, "confirm", lambda *_a, **_k: next(queue))
    monkeypatch.setattr(menu, "plain", lambda *_a: None)
    monkeypatch.setattr(menu, "info", lambda *_a: None)
    monkeypatch.setattr(menu, "_run", lambda cmd, ns: trail["ran"].append((cmd, ns)))
    return trail


def _stub_recommendation(monkeypatch: pytest.MonkeyPatch, arguments: dict[str, Any]) -> None:
    from sgl_cli.config import recommend

    monkeypatch.setattr(
        recommend,
        "recommend_arguments",
        lambda model: recommend.Recommendation(
            arguments=dict(arguments), notes=["a note"], facts=recommend.ModelFacts(params_b=7.0)
        ),
    )


def test_quick_serve_uses_recommended_arguments_when_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """采纳建议 → 那组参数真的进 serve，而不是只打在屏幕上好看。"""
    _stub_recommendation(monkeypatch, {"--mem-fraction-static": 0.88})
    trail = _patch_quick(monkeypatch, answers=[True, True])

    menu._quick_serve_flow()
    assert [cmd for cmd, _ns in trail["ran"]] == ["serve"]
    assert trail["ran"][0][1].arguments == {"--mem-fraction-static": 0.88}
    assert trail["ran"][0][1].port == 30001


def test_quick_serve_can_decline_the_recommendation(monkeypatch: pytest.MonkeyPatch) -> None:
    """用户说不用，就一条参数也别塞 —— 推荐是建议，不是劫持。"""
    _stub_recommendation(monkeypatch, {"--mem-fraction-static": 0.88})
    trail = _patch_quick(monkeypatch, answers=[False, True])

    menu._quick_serve_flow()
    assert trail["ran"][0][1].arguments == {}


def test_quick_serve_does_not_serve_without_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_recommendation(monkeypatch, {})
    trail = _patch_quick(monkeypatch, answers=[False])

    menu._quick_serve_flow()
    assert trail["shown"] and not trail["ran"]


def test_quick_serve_asks_this_machine_before_guessing(monkeypatch: pytest.MonkeyPatch) -> None:
    """有「这台机器上真起来过的那组参数」就先问它，通用推算退到第二位。"""
    _stub_recommendation(monkeypatch, {"--mem-fraction-static": 0.88})
    trail = _patch_quick(monkeypatch, answers=[True, True])
    asked: list[str] = []
    monkeypatch.setattr(
        menu, "_offer_last_run", lambda *_a, **_k: asked.append("last") or {"--tp-size": 8}
    )
    monkeypatch.setattr(
        menu, "_offer_recommendation", lambda *_a, **_k: asked.append("guess") or {}
    )

    menu._quick_serve_flow()
    assert asked == ["last"], "已经问过事实了就不该再问推算"
    assert trail["ran"][0][1].arguments == {"--tp-size": 8}


def test_quick_serve_falls_back_to_recommendation_when_history_declined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """用户不用历史 → 至少还有推算，别让人对着空参数表发呆。"""
    _stub_recommendation(monkeypatch, {"--mem-fraction-static": 0.88})
    trail = _patch_quick(monkeypatch, answers=[True, True])
    monkeypatch.setattr(menu, "_offer_last_run", lambda *_a, **_k: {})

    menu._quick_serve_flow()
    assert trail["ran"][0][1].arguments == {"--mem-fraction-static": 0.88}


def test_optional_switches_are_a_separate_yes_no(monkeypatch: pytest.MonkeyPatch) -> None:
    """MoE 的 ``--ep-size`` / ``--enable-dp-attention`` 单独问，不跟常规建议打包。"""
    from sgl_cli.config import recommend

    def _rec(model: str) -> recommend.Recommendation:
        return recommend.Recommendation(
            arguments={"--tp-size": 8},
            optional={"--ep-size": 8, "--enable-dp-attention": True},
            notes=["MoE model"],
            facts=recommend.ModelFacts(params_b=671.0, is_moe=True),
        )

    monkeypatch.setattr(recommend, "recommend_arguments", _rec)
    monkeypatch.setattr(menu, "plain", lambda *_a: None)
    monkeypatch.setattr(menu, "info", lambda *_a: None)
    monkeypatch.setattr(menu, "confirm", lambda *_a, **_k: True)

    adopted = menu._offer_recommendation("/models/DeepSeek-V3-671B-A37B")
    assert adopted == {"--tp-size": 8, "--ep-size": 8, "--enable-dp-attention": True}


def test_optional_switches_declined_keeps_the_essentials(monkeypatch: pytest.MonkeyPatch) -> None:
    from sgl_cli.config import recommend

    def _rec(model: str) -> recommend.Recommendation:
        return recommend.Recommendation(
            arguments={"--tp-size": 8},
            optional={"--ep-size": 8},
            facts=recommend.ModelFacts(params_b=671.0, is_moe=True),
        )

    monkeypatch.setattr(recommend, "recommend_arguments", _rec)
    monkeypatch.setattr(menu, "plain", lambda *_a: None)
    monkeypatch.setattr(menu, "info", lambda *_a: None)
    answers = iter([True, False])  # 常规建议要，专家并行不要
    monkeypatch.setattr(menu, "confirm", lambda *_a, **_k: next(answers))

    assert menu._offer_recommendation("/models/DeepSeek-V3-671B-A37B") == {"--tp-size": 8}


def test_profile_launch_reuses_arguments_verified_on_this_machine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """空档位 + 这台机器上跑通过 → 那组参数以 ``--set`` 覆盖的形式带下去。

    档位是「意图」，历史是「这台机器上的事实」。手建的空档位往往只填了模型，
    以前只能裸参数起服务，现在会先把验证过的组合递过去。
    """
    from sgl_cli.config.manager import ConfigManager
    from sgl_cli.config.profiles import Profile, record_run

    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    cfg.load()
    cfg.save_profile(Profile(name="k2", model_path="/models/Qwen"))
    record_run(
        cfg.usage_history_file,
        model="/models/Qwen",
        profile="k2",
        arguments={"--tp-size": 8},
        ok=True,
    )
    trail: dict[str, Any] = {"shown": [], "ran": []}
    monkeypatch.setattr(menu, "get_config", lambda: cfg)
    monkeypatch.setattr(menu, "get_server_manager", lambda: _Manager())
    monkeypatch.setattr(menu, "_ask_port", lambda _default: 30001)
    monkeypatch.setattr(menu, "_show_argv", lambda *a, **k: trail["shown"].append((a, k)))
    monkeypatch.setattr(menu, "confirm", lambda *_a, **_k: True)
    monkeypatch.setattr(menu, "plain", lambda *_a: None)
    monkeypatch.setattr(menu, "_run", lambda cmd, ns: trail["ran"].append((cmd, ns)))

    menu._profile_launch("k2")
    ns = trail["ran"][0][1]
    assert ns.profile == "k2"
    assert ns.overrides == ["--tp-size=8"]
    assert trail["shown"][0][0][1] == {"--tp-size": 8}


def test_profile_launch_does_not_second_guess_a_profile_that_has_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """档位里写了参数就以它为准 —— 历史只在空档位时插话。"""
    from sgl_cli.config.manager import ConfigManager
    from sgl_cli.config.profiles import Profile, record_run

    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    cfg.load()
    cfg.save_profile(Profile(name="k2", model_path="/models/Qwen", arguments={"--tp-size": 2}))
    record_run(
        cfg.usage_history_file,
        model="/models/Qwen",
        profile="k2",
        arguments={"--tp-size": 8},
        ok=True,
    )
    trail: dict[str, Any] = {"shown": [], "ran": []}
    monkeypatch.setattr(menu, "get_config", lambda: cfg)
    monkeypatch.setattr(menu, "get_server_manager", lambda: _Manager())
    monkeypatch.setattr(menu, "_ask_port", lambda _default: 30001)
    monkeypatch.setattr(menu, "_show_argv", lambda *a, **k: trail["shown"].append((a, k)))
    monkeypatch.setattr(menu, "confirm", lambda *_a, **_k: True)
    monkeypatch.setattr(menu, "_run", lambda cmd, ns: trail["ran"].append((cmd, ns)))

    menu._profile_launch("k2")
    ns = trail["ran"][0][1]
    assert ns.overrides == []
    assert trail["shown"][0][0][1] == {"--tp-size": 2}


# --------------------------------------------------------------- 官方配方导入


def test_import_flow_is_reachable_from_the_main_menu() -> None:
    assert "import_recipes" in [action for action, _key in menu._MENU_ITEMS]
    assert menu._FLOWS["import_recipes"] is menu._import_flow


def test_import_flow_pasted_command_goes_to_import(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[Any] = []
    monkeypatch.setattr(menu, "_pick", lambda items, _m, **_kw: t("menu.import_command"))
    monkeypatch.setattr(
        menu, "prompt_multiline", lambda _message, **_kw: "sglang serve --model-path /m --tp-size 4"
    )
    monkeypatch.setattr(menu, "_run", lambda cmd, ns: ran.append((cmd, ns)))

    menu._import_flow()
    assert ran and ran[0][0] == "import"
    assert ran[0][1].kind == "command"
    assert "--tp-size 4" in ran[0][1].text


def test_import_flow_multiline_paste_keeps_every_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """多行粘贴：整段命令原样进导入，行尾反斜杠不能只剩第一行就报错。"""
    pasted = (
        "sglang serve \\\n"
        "  --model-path /xxx/xxx \\\n"
        "  --tp 1 \\\n"
        "  --speculative-num-steps 3 \\\n"
        "  --host 0.0.0.0 \\\n"
        "  --port 30000"
    )
    ran: list[Any] = []
    monkeypatch.setattr(menu, "_pick", lambda items, _m, **_kw: t("menu.import_command"))
    monkeypatch.setattr(menu, "prompt_multiline", lambda _message, **_kw: pasted)
    monkeypatch.setattr(menu, "_run", lambda cmd, ns: ran.append((cmd, ns)))

    menu._import_flow()
    assert ran and ran[0][1].text == pasted
    assert "--port 30000" in ran[0][1].text


def test_import_cookbook_flow_picks_vendor_then_recipe(monkeypatch: pytest.MonkeyPatch) -> None:
    from sgl_cli.cli.commands import import_cmds
    from sgl_cli.config.recipes import Recipe

    class _Fetcher:
        def list_vendors(self) -> list[str]:
            return ["Qwen", "DeepSeek"]

        def list_recipes(self, *, vendor=None, include_features=True) -> list[Recipe]:
            return [
                Recipe(id=f"{vendor}/Qwen3", kind="cookbook", source_path="x", title="Qwen3"),
                Recipe(id="vendor/Noise", kind="vendor", source_path="y", title="Noise"),
            ]

    answers = iter(["Qwen", "Qwen3  [dim]Qwen/Qwen3[/dim]"])
    ran: list[Any] = []
    monkeypatch.setattr(import_cmds, "_fetcher", lambda: _Fetcher())
    monkeypatch.setattr(menu, "_pick", lambda items, _m, **_kw: next(answers))
    monkeypatch.setattr(menu, "_run", lambda cmd, ns: ran.append((cmd, ns)))

    menu._import_cookbook_flow()
    assert ran[0][0] == "import" and ran[0][1].kind == "recipe"
    assert ran[0][1].id == "Qwen/Qwen3"


# ------------------------------------------------------------------ 参数表屏


def test_schema_flow_synces_from_the_menu(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[Any] = []
    monkeypatch.setattr(menu, "_pick", lambda items, _m, **_kw: t("menu.schema_sync"))
    monkeypatch.setattr(menu, "_run", lambda cmd, ns: ran.append((cmd, ns)))

    menu._schema_flow()
    assert ran[0] == ("schema", ran[0][1]) and ran[0][1].action == "sync"


def test_system_flow_exposes_the_argument_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """``sgl schema`` 之前只有命令行入口 —— 「看参数表」不该要人先知道命令名。"""
    called: list[str] = []
    monkeypatch.setattr(menu, "_pick", lambda items, _m, **_kw: t("menu.schema"))
    monkeypatch.setattr(menu, "_schema_flow", lambda: called.append("schema"))

    menu._system_flow()
    assert called == ["schema"]


# --------------------------------------------------------------- 档位管理动作


def test_profile_actions_offer_model_and_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """内置档位「选了就起不来」的根因：菜单里没有给档位配模型/环境变量的地方。"""
    seen: dict[str, Any] = {}

    def fake_pick(items: list[str], _message: str, **_kw: Any) -> str:
        seen["items"] = list(items)
        return t("menu.profile_set_model")

    monkeypatch.setattr(menu, "_pick", fake_pick)
    monkeypatch.setattr(menu, "_profile_set_model", lambda name: seen.setdefault("set", name))

    menu._profile_actions("通用对话 7B")
    assert t("menu.profile_set_model") in seen["items"]
    assert t("menu.profile_edit_env") in seen["items"]
    assert seen["set"] == "通用对话 7B"


def test_profile_launch_reports_the_environment_it_will_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """回显必须带上 env：官方 MoE 的 SGLANG_OPT_* 漏了就是另一种起不来。"""
    profile_env = {"SGLANG_OPT_FP8_WO_A_GEMM": "1"}
    trail = _patch_launch(monkeypatch, confirmed=True)
    trail["profile"].environment = profile_env

    menu._profile_launch("k2")
    assert trail["shown"][0][1]["environment"] == profile_env


# --------------------------------------------------------------- 模型管理


def test_model_flow_can_forget_a_recent_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from sgl_cli.cli.commands import config_cmds

    captured: list[Any] = []
    answers = iter([t("menu.model_remove"), "/models/gone", None])
    monkeypatch.setattr(menu, "_pick", lambda items, _m, **_kw: next(answers))
    monkeypatch.setattr(menu, "prompt_text", lambda _message, **_kw: next(answers))
    monkeypatch.setattr(menu, "_capture", lambda fn, ns: captured.append(ns))
    monkeypatch.setattr(menu, "pause", lambda *_a: None)
    monkeypatch.setattr(config_cmds, "cmd_model", lambda ns: 0)

    menu._model_flow()
    assert [ns.action for ns in captured] == ["rm"]
    assert captured[0].name == "/models/gone"


# ---------------------------------- 档位编辑参数：删掉的参数必须存得下去（真机回归）


class _EditCfg:
    def __init__(self, profile):
        self.profile = profile
        self.saved = None

    def get_profile(self, name):
        return self.profile if name == self.profile.name else None

    def save_profile(self, profile):
        self.saved = dict(profile.arguments)


def _patch_edit(monkeypatch, cfg, edited, *, confirm_answer=None, asked=None, said=None):
    from sgl_cli.cli.commands import menu
    from sgl_cli.ui import argform

    monkeypatch.setattr(menu, "get_config", lambda: cfg)
    monkeypatch.setattr(argform, "browse_arguments", lambda *a, **k: edited)
    monkeypatch.setattr(menu, "_show_argv", lambda *a, **k: None)
    monkeypatch.setattr(menu, "_profile_environment", lambda p: {})
    monkeypatch.setattr(menu, "pause", lambda *a: None)

    def fake_confirm(question, *, destructive=False, **kw):
        if asked is not None:
            asked.append(kw)
        return True if confirm_answer is None else confirm_answer

    monkeypatch.setattr(menu, "confirm", fake_confirm)
    if said is not None:
        monkeypatch.setattr(menu, "info", lambda msg: said.append(str(msg)))
        monkeypatch.setattr(menu, "success", lambda msg: said.append(str(msg)))
    return menu


def _spec_profile():
    from sgl_cli.config.profiles import Profile

    return Profile(
        name="p1",
        model_path="/m",
        arguments={
            "--tp": 1,
            "--speculative-algorithm": "NEXTN",
            "--speculative-num-steps": 3,
            "--speculative-eagle-topk": 1,
        },
    )


def test_profile_edit_removals_save_with_enter_default(monkeypatch) -> None:
    """删完 4 条 ``--speculative-*`` 后，保存确认按回车 = 存。

    真机：用户在表单里删了参数，在「存进档位？(y/N)」按回车 = 默默选了不保存，
    重开一看全还在 —— 这就是「取消设置后状态没变化」报上来的现场。
    """
    from sgl_cli.i18n import t

    cfg = _EditCfg(_spec_profile())
    asked, said = [], []
    menu = _patch_edit(monkeypatch, cfg, {"--tp": 1}, asked=asked, said=said)
    menu._profile_edit_arguments("p1")
    assert cfg.saved == {"--tp": 1}
    assert asked and asked[0].get("default") is True
    text = " ".join(said)
    # 删掉的东西必须点名：看不见删除发生过的证据，用户就只能怀疑没删成
    assert "--speculative-algorithm" in text and "--speculative-num-steps" in text
    assert t("menu.changes_removed", flags="") in text


def test_profile_edit_declining_save_keeps_old_arguments(monkeypatch) -> None:
    cfg = _EditCfg(_spec_profile())
    menu = _patch_edit(monkeypatch, cfg, {"--tp": 1}, confirm_answer=False)
    menu._profile_edit_arguments("p1")
    assert cfg.saved is None
    assert "--speculative-algorithm" in cfg.profile.arguments


def test_profile_edit_without_changes_never_asks(monkeypatch) -> None:
    """没改任何东西就别问保存：多一屏无意义的 y/N 只会教会用户乱按回车。"""
    from sgl_cli.i18n import t

    profile = _spec_profile()
    cfg = _EditCfg(profile)
    asked, said = [], []
    menu = _patch_edit(monkeypatch, cfg, dict(profile.arguments), asked=asked, said=said)
    menu._profile_edit_arguments("p1")
    assert cfg.saved is None
    assert asked == []
    assert t("menu.profile_unchanged") in " ".join(said)


def test_profile_edit_ctrl_c_changes_nothing(monkeypatch) -> None:
    cfg = _EditCfg(_spec_profile())
    asked = []
    menu = _patch_edit(monkeypatch, cfg, None, asked=asked)
    menu._profile_edit_arguments("p1")
    assert cfg.saved is None and asked == []


# ------------------------------------------------------------------ confirm 的空回车语义


def test_confirm_empty_enter_follows_default(monkeypatch) -> None:
    """``default=True`` 时回车 = 是（[Y/n]），``default=False`` 时回车 = 否。

    钉死这次事故的根因之一：旧 confirm 空输入永远是「否」，删参数的成果
    一次乱按就没了。
    """
    from sgl_cli.i18n import t
    from sgl_cli.ui import common

    monkeypatch.setattr("builtins.input", lambda prompt="": prompt)
    captured: list[str] = []
    monkeypatch.setattr("builtins.input", lambda prompt="": captured.append(prompt) or "")
    assert common.confirm("x?", default=True) is True
    assert t("common.confirm_ye_suffix") in captured[-1]
    assert common.confirm("x?") is False
    assert t("common.confirm_yn_suffix") in captured[-1]


def test_confirm_explicit_answers_still_win(monkeypatch) -> None:
    from sgl_cli.ui import common

    for typed, expected in (("n", False), ("y", True), ("Y", True), ("no", False)):
        monkeypatch.setattr("builtins.input", lambda _p="", _t=typed: _t)
        assert common.confirm("x?", default=True) is expected, typed
    monkeypatch.setattr("builtins.input", lambda _p="": "yes")
    assert common.confirm("x?", destructive=True) is True
    monkeypatch.setattr("builtins.input", lambda _p="": "y")
    assert common.confirm("x?", destructive=True) is False  # 危险操作要敲全词


# ------------------------------------------- 启动完成 → 直接递上实时看板（真机反馈）


def test_launch_success_offers_dashboard(monkeypatch: pytest.MonkeyPatch) -> None:
    """刚等完启动是最想看看板的一刻，入口必须就地递到手边（方向键选得到）。"""
    from sgl_cli.i18n import t

    ran: list = []
    monkeypatch.setattr(menu, "_run", lambda cmd, ns: ran.append((cmd, ns)) or None)

    class _Running:
        running = True

    monkeypatch.setattr(menu, "get_server_manager", lambda: _Running())
    asked: list = []
    monkeypatch.setattr(
        menu,
        "_pick",
        lambda items, message, **kw: asked.append((items, message)) or items[0],
    )
    opened: list = []
    monkeypatch.setattr(menu, "_dashboard_flow", lambda: opened.append(True) or None)

    menu._serve_and_offer_dashboard(menu._ns(model="m"))

    assert [cmd for cmd, _ in ran] == ["serve"]
    assert asked and t("menu.open_dashboard") in asked[0][0]
    assert t("menu.back_to_menu") in asked[0][0]
    assert opened == [True]


def test_launch_failure_does_not_offer_dashboard(monkeypatch: pytest.MonkeyPatch) -> None:
    """没起来就别推销看板 —— 拿 manager.running 说话，不问失败的人「要不要看看板」。"""

    class _Stopped:
        running = False

    monkeypatch.setattr(menu, "_run", lambda *_a: None)
    monkeypatch.setattr(menu, "get_server_manager", lambda: _Stopped())
    monkeypatch.setattr(
        menu, "_pick", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("不该问"))
    )
    opened: list = []
    monkeypatch.setattr(menu, "_dashboard_flow", lambda: opened.append(True) or None)

    menu._serve_and_offer_dashboard(menu._ns(model="m"))
    assert opened == []


def test_dashboard_probe_failure_stays_quiet(monkeypatch: pytest.MonkeyPatch) -> None:
    """探测服务状态本身炸了 → 沉默返回，绝不能把菜单带崩。"""
    monkeypatch.setattr(menu, "_run", lambda *_a: None)

    def _boom() -> None:
        raise RuntimeError("探测炸了")

    monkeypatch.setattr(menu, "get_server_manager", _boom)
    opened: list = []
    monkeypatch.setattr(menu, "_dashboard_flow", lambda: opened.append(True) or None)

    assert menu._serve_and_offer_dashboard(menu._ns(model="m")) is None
    assert opened == []


# --------------------------------------------------------------- 自定义参数存档位


def test_custom_config_offers_to_save_the_edited_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """表单里改的参数必须能落盘：以前只有「模型配置管理」能存，自定义参数改完就没了。"""
    from sgl_cli.config.manager import ConfigManager
    from sgl_cli.ui import argform

    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    cfg.load()
    served: list[Any] = []
    answers = iter([True, True])  # 先同意存档位，再同意启动
    monkeypatch.setattr(menu, "get_config", lambda: cfg)
    monkeypatch.setattr(menu, "get_server_manager", lambda: _Manager())
    monkeypatch.setattr(menu, "_pick_model", lambda _default=None: "/models/Qwen2.5-7B")
    monkeypatch.setattr(menu, "_ask_port", lambda _default: 30001)
    monkeypatch.setattr(menu, "_offer_recommendation", lambda _model: {})
    monkeypatch.setattr(
        argform,
        "browse_arguments",
        lambda initial, **_kw: {"--tp-size": 4, "--mem-fraction-static": 0.85},
    )
    monkeypatch.setattr(menu, "_show_argv", lambda *a, **k: None)
    monkeypatch.setattr(menu, "confirm", lambda *_a, **_k: next(answers))
    monkeypatch.setattr(menu, "prompt_text", lambda _message, **_kw: "my-qwen")
    monkeypatch.setattr(menu, "_serve_and_offer_dashboard", lambda ns: served.append(ns))

    menu._custom_config_flow()

    saved = cfg.get_profile("my-qwen")
    assert saved is not None
    assert saved.model_path == "/models/Qwen2.5-7B"
    assert saved.arguments == {"--tp-size": 4, "--mem-fraction-static": 0.85}
    assert served and served[0].arguments == {"--tp-size": 4, "--mem-fraction-static": 0.85}


def test_custom_config_skips_save_when_nothing_edited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """一个参数都没选就不问存档位 —— 存空档位没有意义。"""
    from sgl_cli.ui import argform

    asked: list[Any] = []
    prompted: list[Any] = []
    monkeypatch.setattr(menu, "get_server_manager", lambda: _Manager())
    monkeypatch.setattr(menu, "_pick_model", lambda _default=None: "/models/Qwen2.5-7B")
    monkeypatch.setattr(menu, "_ask_port", lambda _default: 30001)
    monkeypatch.setattr(menu, "_offer_recommendation", lambda _model: {})
    monkeypatch.setattr(argform, "browse_arguments", lambda initial, **_kw: {})
    monkeypatch.setattr(menu, "_show_argv", lambda *a, **k: None)
    monkeypatch.setattr(menu, "confirm", lambda *_a, **_k: asked.append(True) or False)
    monkeypatch.setattr(menu, "prompt_text", lambda _message, **_kw: prompted.append(True) or "x")
    monkeypatch.setattr(menu, "_serve_and_offer_dashboard", lambda ns: None)

    menu._custom_config_flow()
    # 空参数只问「手敲兜底？」和「启动？」两次，不该再多问存档位（不弹档位名）
    assert len(asked) == 2
    assert prompted == []


def test_launch_profile_persists_verified_reuse_into_the_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """空档位顶上「这台机器验证过的参数」后，确认就写回档位，下次不再每次都问。"""
    from sgl_cli.config.manager import ConfigManager
    from sgl_cli.config.profiles import Profile, record_run

    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    cfg.load()
    cfg.save_profile(Profile(name="k2", model_path="/models/Qwen"))
    record_run(
        cfg.usage_history_file,
        model="/models/Qwen",
        profile="k2",
        arguments={"--tp-size": 8},
        ok=True,
    )
    monkeypatch.setattr(menu, "get_config", lambda: cfg)
    monkeypatch.setattr(menu, "get_server_manager", lambda: _Manager())
    monkeypatch.setattr(menu, "_ask_port", lambda _default: 30001)
    monkeypatch.setattr(menu, "_show_argv", lambda *a, **k: None)
    monkeypatch.setattr(menu, "confirm", lambda *_a, **_k: True)
    monkeypatch.setattr(menu, "_run", lambda cmd, ns: None)

    menu._profile_launch("k2")

    saved = cfg.get_profile("k2")
    assert saved is not None
    assert saved.arguments == {"--tp-size": 8}


def test_no_running_server_reports_once_without_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    """没服务只报一句、不等回车：以前 pause + 下一屏再报再 pause，是三连重复。"""
    monkeypatch.setattr(menu, "_running_servers", lambda: [])
    monkeypatch.setattr(menu, "pause", lambda *_a, **_k: pytest.fail("没服务不该 pause"))
    reported: list[str] = []
    monkeypatch.setattr(menu, "info", lambda msg: reported.append(msg))

    assert menu._server_rows_or_none() is None
    assert reported == [t("menu.no_running_server")]
