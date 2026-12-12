"""参数表单（``ui/argform.py``）的行为测试。

这个模块存在的理由是「没人该为了启动模型去记参数名」，所以钉死的都是
**会不会把人逼回去记东西** 的那几件事：

* 分组屏必须按 ``argument_categories.json`` 的 ``order`` 排，并显示每组已设几条；
* 数字参数给数字输入、非法值重新问（不能把 ``abc`` 发给 sglang）；
* 布尔是三态：启用 / 显式关闭 / 取消设置（``false`` 和「没设」是两回事）；
* 参数表里没有的键要看得见、删得掉，不能被表单吞掉；
* Ctrl-C 返回 ``None``，调用方据此**什么都不存**。

交互用队列假对象驱动，不碰真终端（真 pty 归 ``scripts/check_menu_pty.py``）。
"""

from __future__ import annotations

from typing import Any, Iterator

import pytest

from sgl_cli.config.schemas import ArgumentInfo
from sgl_cli.i18n import t
from sgl_cli.ui import argform

BACK = "BACK"


class Script:
    """队列驱动的假交互：``unified_prompt`` / ``prompt_text`` 依次吐出预设答案。"""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.asked: list[tuple[str, str, list[str]]] = []

    def choices(self, index: int = 0) -> list[str]:
        """第 ``index`` 屏看到的选项（连标题一起记，断言才不用猜）。"""
        return self.asked[index][2]

    def message(self, index: int = 0) -> str:
        return self.asked[index][1]

    def unified_prompt(self, key: str, message: str, choices, **_kw):  # noqa: ANN001, ARG002
        self.asked.append((key, message, list(choices)))
        if not self.answers:
            raise AssertionError(f"交互脚本用尽，还问了一屏 {key}: {list(choices)[:3]}")
        answer = self.answers.pop(0)
        if callable(answer):
            answer = answer(list(choices))
        return answer

    def prompt_text(self, message: str, **_kw):  # noqa: ARG002
        self.asked.append(("text", message, []))
        if not self.answers:
            raise AssertionError(f"交互脚本用尽，还在要文本：{message}")
        return self.answers.pop(0)


def _patch_ui(monkeypatch: pytest.MonkeyPatch, script: Script) -> None:
    monkeypatch.setattr(argform, "unified_prompt", script.unified_prompt)
    monkeypatch.setattr(argform, "prompt_text", script.prompt_text)


_ARGS: list[ArgumentInfo] = [
    ArgumentInfo(flag="--model-path", type="str", group="model", priority=0, help="模型路径"),
    ArgumentInfo(
        flag="--dtype",
        type="str",
        group="model",
        priority=1,
        ui="select",
        choices=["auto", "bfloat16", "float16"],
        default="auto",
        help="权重量化类型",
    ),
    ArgumentInfo(
        flag="--trust-remote-code",
        type="bool",
        group="model",
        priority=2,
        ui="toggle",
        default=False,
        help="信任仓库里的自定义代码",
    ),
    ArgumentInfo(
        flag="--tp-size",
        type="int",
        group="parallel",
        priority=3,
        ui="number",
        help="张量并行度",
    ),
    ArgumentInfo(
        flag="--mem-fraction-static",
        type="float",
        group="schedule",
        priority=4,
        ui="number",
        default=0.88,
        help="静态显存占比",
    ),
]

_CATEGORIES = {
    "model": {"label": "模型", "label_en": "Model", "order": 1},
    "schedule": {"label": "调度与显存", "label_en": "Scheduling", "order": 2},
    "parallel": {"label": "并行", "label_en": "Parallelism", "order": 3},
}


class StubSchema:
    def __init__(
        self,
        args: list[ArgumentInfo],
        categories: dict[str, dict[str, Any]],
        source: str = "synced",
        age_days: int | None = None,
        stale: bool = False,
    ) -> None:
        self._by_flag = {info.flag: info for info in args}
        self._categories = categories
        self.source = source
        self.sglang_version = "1.0.0"
        # 表龄只影响表头那一行；不给就是「不知道多大」（桩对象的常态）
        self._age_days = age_days
        self._stale = stale

    def list_all_arguments(self) -> list[ArgumentInfo]:
        return sorted(self._by_flag.values(), key=lambda a: a.priority)

    def get_argument_info(self, flag: str) -> ArgumentInfo | None:
        return self._by_flag.get(flag)

    def category_meta(self, group: str) -> dict[str, Any]:
        return self._categories.get(group, {})

    def age_days(self) -> int | None:
        return self._age_days

    def is_stale(self) -> bool:
        return self._stale


@pytest.fixture(autouse=True)
def _force_zh(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """把界面语言钉成中文：标签、``t()`` 、断言里的字符串必须是同一套。"""
    from sgl_cli.i18n.manager import I18nManager, set_i18n

    set_i18n(I18nManager("zh"))
    yield
    set_i18n(None)


@pytest.fixture(autouse=True)
def _stub_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(argform, "get_schema_manager", lambda: StubSchema(_ARGS, _CATEGORIES))


@pytest.fixture
def browse(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    """``browse(**kw)`` 用队列答案驱动一次完整表单。"""

    def run(script: Script, **kw: Any) -> dict[str, Any] | None:
        _patch_ui(monkeypatch, script)
        return argform.browse_arguments(**kw)

    return run


# --------------------------------------------------------------- 参数表从哪来


class StubConfig:
    """假配置：只给参数表单要的两个接口，并记下同步有没有被调。"""

    def __init__(self, binary: str = "/opt/venv/bin/sglang", *, boom: bool = False) -> None:
        self.binary = binary
        self.boom = boom
        self.synced_with: list[str] = []
        self.invalidated: list[bool] = []

    def get_sglang_binary(self) -> str:
        return self.binary

    def sync_now(self, *, sglang: str | None = None) -> None:
        self.synced_with.append(sglang or "?")
        if self.boom:
            raise RuntimeError("sglang --help 超时")

    def invalidate_schema_cache(self) -> None:
        self.invalidated.append(True)


def _stub_manager(monkeypatch: pytest.MonkeyPatch, source: str) -> StubSchema:
    stub = StubSchema(_ARGS, _CATEGORIES, source)

    def fake() -> StubSchema:
        return stub

    monkeypatch.setattr(argform, "get_schema_manager", fake)
    return stub


@pytest.fixture
def sync_env(monkeypatch: pytest.MonkeyPatch) -> StubConfig:
    """可控的「本机装没装 sglang」+ 可观察的 ``sync_now``。"""
    import sgl_cli.config as config_pkg

    config = StubConfig()
    monkeypatch.setattr(config_pkg, "get_config", lambda: config)
    monkeypatch.setattr(argform, "_sync_attempted", False)
    return config


def test_bundled_table_triggers_auto_sync(browse, sync_env, monkeypatch) -> None:
    """只有内置精简表时先去本机 sglang 拉全量 —— 不然冷门参数就得靠人背。"""
    _stub_manager(monkeypatch, "bundled")
    monkeypatch.setattr(argform, "_is_executable", lambda _b: True)
    assert browse(Script(BACK)) == {}
    assert sync_env.synced_with == ["/opt/venv/bin/sglang"]


def test_synced_table_is_left_alone(browse, sync_env, monkeypatch) -> None:
    _stub_manager(monkeypatch, "synced")
    monkeypatch.setattr(argform, "_is_executable", lambda _b: True)
    browse(Script(BACK))
    assert sync_env.synced_with == []


def test_no_sglang_binary_skips_sync(browse, sync_env, monkeypatch) -> None:
    _stub_manager(monkeypatch, "bundled")
    monkeypatch.setattr(argform, "_is_executable", lambda _b: False)
    browse(Script(BACK))
    assert sync_env.synced_with == []


def test_sync_failure_falls_back_to_short_table(browse, monkeypatch) -> None:
    import sgl_cli.config as config_pkg

    config = StubConfig(boom=True)
    monkeypatch.setattr(config_pkg, "get_config", lambda: config)
    monkeypatch.setattr(argform, "_sync_attempted", False)
    _stub_manager(monkeypatch, "bundled")
    monkeypatch.setattr(argform, "_is_executable", lambda _b: True)
    assert browse(Script(BACK)) == {}  # 同步炸了也必须还能改参数
    assert config.synced_with == ["/opt/venv/bin/sglang"]


def test_sync_attempted_once_per_process(browse, sync_env, monkeypatch) -> None:
    _stub_manager(monkeypatch, "bundled")
    monkeypatch.setattr(argform, "_is_executable", lambda _b: True)
    browse(Script(BACK))
    browse(Script(BACK))
    assert sync_env.synced_with == ["/opt/venv/bin/sglang"]


def test_sync_success_rereads_the_table(browse, sync_env, monkeypatch) -> None:
    """同步完必须作废参数表缓存并重新拿一次 —— 拉完还用旧表等于白同步。

    钉住两个真炸过的 bug：① 同步后调的是 ``get_schema_manager().cache_clear()``，
    那是从 vllm-cli 抄来的（那边确实挂 ``@lru_cache``），这里没有那个属性，
    AttributeError 直接把参数表单炸掉；② ``get_schema_manager()`` 曾是 ``@lru_cache``
    的进程级单例，而表按配置目录存 —— 谁先问谁定调，``--config-dir`` 换目录后仍拿
    旧目录那份大表判「参数不存在」。现在 memo 在 ConfigManager 上、由
    ``invalidate_schema_cache()`` 作废（见 ``test_schema_manager_scope.py``）。
    上面那个 ``fake`` 故意不带任何额外属性，多调一个不存在的方法就会炸在这里。
    """
    thin = StubSchema(_ARGS[:1], _CATEGORIES, "bundled")
    full = StubSchema(_ARGS, _CATEGORIES, "synced")
    seen: list[StubSchema] = []
    tables = iter([thin, full, full, full, full])

    def fake() -> StubSchema:
        table = next(tables)
        seen.append(table)
        return table

    monkeypatch.setattr(argform, "get_schema_manager", fake)
    monkeypatch.setattr(argform, "_is_executable", lambda _b: True)

    script = Script(BACK)
    assert browse(script) == {}
    assert sync_env.synced_with == ["/opt/venv/bin/sglang"]
    assert sync_env.invalidated == [True], "写完表必须作废缓存，否则读的还是旧表"
    assert seen[0] is thin, "同步前查的是本地那份精简表"
    assert seen[1] is full, "同步后重新拿的必须是新表"
    assert "5" in script.message(), "表头条数来自新表，不是同步前那份"


def test_table_note_names_the_source_and_version(browse, sync_env) -> None:
    """表头得说清表从哪来：参数找不到时这是第一行线索。"""
    script = Script(BACK)
    browse(script)
    heading = script.message()
    assert "5" in heading  # 条数来自表本身，不是写死的
    assert "1.0.0" in heading and "来自本机 sglang" in heading


def test_fresh_table_note_keeps_source_and_drops_age(browse, monkeypatch) -> None:
    """刚同步的表只报来源。天数是过期才需要的提醒，不是常驻签名。"""
    table = StubSchema(_ARGS, _CATEGORIES, "synced", age_days=0)
    monkeypatch.setattr(argform, "get_schema_manager", lambda: table)
    script = Script(BACK)
    browse(script)
    heading = script.message()
    assert "来自本机 sglang" in heading, "来源被天数顶掉了"
    assert "天前" not in heading


def test_stale_table_note_names_both_source_and_age(browse, monkeypatch) -> None:
    """过期时来源和天数同时在场 —— 少一个都看不出该不该重拉。"""
    table = StubSchema(_ARGS, _CATEGORIES, "synced", age_days=45, stale=True)
    monkeypatch.setattr(argform, "get_schema_manager", lambda: table)
    script = Script(BACK)
    browse(script)
    heading = script.message()
    assert "来自本机 sglang" in heading and "45" in heading


def test_is_executable_rejects_weird_paths() -> None:
    assert argform._is_executable("sglang-not-here-xyz") is False
    assert argform._is_executable("x\x00y") is False


# --------------------------------------------------------------- 分组屏形状


def test_group_screen_orders_categories_by_declared_order(browse) -> None:
    script = Script(BACK)
    browse(script)
    choices = script.choices()
    labels = [
        choice for choice in choices if "模型" in choice or "调度" in choice or "并行" in choice
    ]
    assert [label.strip().split()[0] for label in labels] == ["模型", "调度与显存", "并行"]


def test_group_screen_shows_how_many_args_are_set(browse) -> None:
    script = Script(BACK)
    browse(script, initial={"--tp-size": 4})
    choices = script.choices()
    parallel = next(choice for choice in choices if "并行" in choice)
    assert "★" in parallel and "1/1" in parallel


def test_done_returns_the_dict_and_back_keeps_it(browse) -> None:
    done = t_done()
    assert browse(Script(done), initial={"--dtype": "auto"}) == {"--dtype": "auto"}
    assert browse(Script(BACK), initial={"--dtype": "auto"}) == {"--dtype": "auto"}


def test_ctrl_c_aborts_the_whole_form(browse) -> None:
    assert browse(Script(None), initial={"--dtype": "auto"}) is None


def t_done() -> str:
    from sgl_cli.i18n import t

    return t("argform.done")


# --------------------------------------------------------------- 按类型给控件


def test_number_arg_stores_a_real_int(browse) -> None:
    script = Script(
        lambda choices: next(c for c in choices if "并行" in c),
        lambda choices: next(c for c in choices if "--tp-size" in c),
        "8",
        BACK,
        t_done(),
    )
    assert browse(script) == {"--tp-size": 8}


def test_number_arg_reprompts_on_junk(browse) -> None:
    script = Script(
        lambda choices: next(c for c in choices if "并行" in c),
        lambda choices: next(c for c in choices if "--tp-size" in c),
        "abc",
        "4",
        BACK,
        t_done(),
    )
    assert browse(script) == {"--tp-size": 4}


def test_blank_number_means_do_not_set(browse) -> None:
    script = Script(
        lambda choices: next(c for c in choices if "调度" in c),
        lambda choices: next(c for c in choices if "--mem-fraction-static" in c),
        "",
        BACK,
        t_done(),
    )
    assert browse(script) == {}


def test_float_arg_parses_float(browse) -> None:
    script = Script(
        lambda choices: next(c for c in choices if "调度" in c),
        lambda choices: next(c for c in choices if "--mem-fraction-static" in c),
        "0.75",
        BACK,
        t_done(),
    )
    assert browse(script) == {"--mem-fraction-static": 0.75}


@pytest.mark.parametrize(
    ("pick", "expected"),
    [("on", {"--trust-remote-code": True}), ("off", {"--trust-remote-code": False})],
)
def test_bool_arg_true_and_false(browse, pick: str, expected: dict[str, Any]) -> None:
    from sgl_cli.i18n import t

    label = t(f"argform.{pick}")
    script = Script(
        lambda choices: next(c for c in choices if "模型" in c),
        lambda choices: next(c for c in choices if "--trust-remote-code" in c),
        label,
        BACK,
        t_done(),
    )
    assert browse(script) == expected


def test_bool_arg_unset_removes_the_key(browse) -> None:
    from sgl_cli.i18n import t

    script = Script(
        lambda choices: next(c for c in choices if "模型" in c),
        lambda choices: next(c for c in choices if "--trust-remote-code" in c),
        t("argform.unset"),
        BACK,
        t_done(),
    )
    assert browse(script, initial={"--trust-remote-code": True}) == {}


def test_choice_arg_lists_schema_choices(browse) -> None:
    script = Script(
        lambda choices: next(c for c in choices if "模型" in c),
        lambda choices: next(c for c in choices if "--dtype" in c),
        "bfloat16",
        BACK,
        t_done(),
    )
    assert browse(script) == {"--dtype": "bfloat16"}
    # 选项直接取自参数表：用户不需要知道有哪些合法值
    choices = script.choices(2)
    assert {"auto", "bfloat16", "float16", t("argform.unset")} <= set(choices)


# ------------------------------------------------------------------ 搜索/表外


def test_search_finds_an_argument_in_another_group(browse) -> None:
    from sgl_cli.i18n import t

    script = Script(
        t("argform.search_all"),
        "tp-size",
        lambda choices: next(c for c in choices if "--tp-size" in c),
        "4",
        t_done(),
    )
    assert browse(script) == {"--tp-size": 4}


def test_unknown_key_is_visible_and_deletable(browse) -> None:
    from sgl_cli.i18n import t

    script = Script(
        lambda choices: next(c for c in choices if t("argform.untitled_group") in c),
        lambda choices: next(c for c in choices if "--brand-new-flag" in c),
        t("argform.delete"),
        t_done(),
    )
    assert browse(script, initial={"--brand-new-flag": 1}) == {}


def test_unknown_key_survives_when_kept(browse) -> None:
    from sgl_cli.i18n import t

    script = Script(
        lambda choices: next(c for c in choices if t("argform.untitled_group") in c),
        lambda choices: next(c for c in choices if "--brand-new-flag" in c),
        t("argform.keep"),
        t("argform.done"),  # 留着它之后还在「表外参数」屏，得手动退出
        t_done(),
    )
    assert browse(script, initial={"--brand-new-flag": 1}) == {"--brand-new-flag": 1}


def test_manual_entry_merges_typed_pairs(browse) -> None:
    from sgl_cli.i18n import t

    script = Script(t("argform.manual"), "tp-size=4 dtype=bfloat16", t_done())
    assert browse(script) == {"--tp-size": 4, "--dtype": "bfloat16"}


def test_model_path_is_hidden_from_the_form(browse) -> None:
    """模型路径在上面单独问，表单里再出现一次就会有两份真相。"""
    script = Script(
        lambda choices: next(c for c in choices if "模型" in c),
        BACK,
        t_done(),
    )
    assert browse(script, exclude=["--model-path"]) == {}
    choices = script.choices(1)  # 模型那一组
    assert not any("--model-path" in choice for choice in choices)
    assert any("--dtype" in choice for choice in choices)


# ------------------------------------------------------------------ 大组要过滤


def _many_args(group: str, count: int) -> list[ArgumentInfo]:
    return [
        ArgumentInfo(flag=f"--opt-{index}", type="int", group=group, priority=index, help="调优项")
        for index in range(count)
    ]


def _big_table(monkeypatch: pytest.MonkeyPatch, count: int = 60) -> None:
    monkeypatch.setattr(
        argform,
        "get_schema_manager",
        lambda: StubSchema([*_many_args("parallel", count), *_ARGS], _CATEGORIES),
    )


def test_big_group_asks_for_a_filter_before_listing(browse, monkeypatch) -> None:
    """60 条的组直接列出来等于没分组：先要过滤词，屏幕只装常用那一屏。"""
    _big_table(monkeypatch)
    script = Script(
        lambda choices: next(c for c in choices if "并行" in c),
        "opt-7",
        lambda choices: next(c for c in choices if "--opt-7" in c),
        "3",
        BACK,
        t_done(),
    )
    assert browse(script) == {"--opt-7": 3}
    assert script.asked[1][0] == "text"  # 进组第一问是过滤词，不是 60 行清单
    assert len(script.asked[2][2]) <= argform._GROUP_PAGE + 1


def test_empty_filter_shows_the_first_page_only(browse, monkeypatch) -> None:
    _big_table(monkeypatch)
    script = Script(
        lambda choices: next(c for c in choices if "并行" in c),
        "",
        BACK,
        t_done(),
    )
    browse(script)
    assert len(script.asked[2][2]) == argform._GROUP_PAGE + 1  # +1 是「换个过滤词」
    total = 60 + sum(1 for info in _ARGS if info.group == "parallel")
    assert f"共 {total} 条" in script.asked[2][1]


def test_filter_that_matches_nothing_gives_up_gracefully(browse, monkeypatch) -> None:
    _big_table(monkeypatch)
    script = Script(
        lambda choices: next(c for c in choices if "并行" in c),
        "zzz-nope",
        t_done(),
    )
    assert browse(script) == {}


def test_small_group_does_not_ask_for_a_filter(browse) -> None:
    script = Script(
        lambda choices: next(c for c in choices if "并行" in c),
        BACK,
        t_done(),
    )
    browse(script)
    assert script.asked[1][0] == "arg"  # 小组直接进参数列表


# --------------------------------------------------------------- 命令拼装回显


def test_render_argv_uses_the_real_launch_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    """回显的命令必须由**启动用的那个函数**生成，不能菜单自己拼一份。"""
    from sgl_cli.server import process

    captured: dict[str, Any] = {}

    def fake(binary: str, model: str, arguments: dict[str, Any] | None = None, **_kw: Any):
        captured["arguments"] = arguments
        argv = [binary, "--model-path", model]
        for flag, value in (arguments or {}).items():
            argv += [flag] if value is True else [flag, str(value)]
        return argv

    monkeypatch.setattr(process, "build_serve_command", fake)
    line = argform.render_argv("/m/Qwen", {"--tp-size": 8}, binary="sglang", port=30000)
    assert line == "sglang --model-path /m/Qwen --tp-size 8 --port 30000"
    # 表单里已经写了端口就不要被默认值盖掉
    assert (
        argform.render_argv("/m", {"--port": 1234}, port=30000)
        == "sglang --model-path /m --port 1234"
    )


# --------------------------------------------------------------- 环境变量编辑屏


def test_browse_environment_adds_a_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Script(
        t("argform.env_add"),
        "SGLANG_OPT_FP8_WO_A_GEMM",
        "1",
        t("argform.done"),
    )
    _patch_ui(monkeypatch, script)
    assert argform.browse_environment({}) == {"SGLANG_OPT_FP8_WO_A_GEMM": "1"}


def test_browse_environment_edits_and_deletes(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Script(
        "  A = 1",
        t("argform.env_edit"),
        "9",
        "  B = 2",
        t("argform.env_delete"),
        t("argform.done"),
    )
    _patch_ui(monkeypatch, script)
    assert argform.browse_environment({"A": "1", "B": "2"}) == {"A": "9"}


def test_browse_environment_invalid_key_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Script(t("argform.env_add"), "1BAD", t("argform.done"))
    _patch_ui(monkeypatch, script)
    assert argform.browse_environment({}) == {}


def test_browse_environment_ctrl_c_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_ui(monkeypatch, Script(None))
    assert argform.browse_environment({"A": "1"}) is None


# --------------------------------------------------------------- 常用 / 更多分层


def test_effective_importance_recomputes_missing_field() -> None:
    tp = ArgumentInfo(flag="--tp-size", group="parallel")
    obscure = ArgumentInfo(flag="--mystery-toggle", group="advanced")
    assert argform._effective_importance(tp) == "critical"
    assert argform._effective_importance(obscure) == "expert"


def test_group_flow_puts_common_args_first_and_hides_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = [
        ArgumentInfo(flag="--tp-size", group="parallel", help="tensor parallel"),
        ArgumentInfo(flag="--mystery-toggle", group="advanced", help="rare"),
    ]
    script = Script(
        lambda choices: next(c for c in choices if "Show more" in c or "更多" in c),
        BACK,
    )
    _patch_ui(monkeypatch, script)
    argform._group_flow(None, {}, pool)

    first = script.choices(0)
    assert any("--tp-size" in label for label in first)
    assert not any("--mystery-toggle" in label for label in first)
    assert any("--mystery-toggle" in label for label in script.choices(1))


def test_render_argv_prefixes_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    from sgl_cli.server import process

    monkeypatch.setattr(
        process,
        "build_serve_command",
        lambda binary, model, arguments=None, **_kw: [binary, "--model-path", model],
    )
    line = argform.render_argv(
        "/m/Qwen",
        {},
        binary="sglang",
        environment={"SGLANG_OPT_FP8_WO_A_GEMM": "1", "A": "two words"},
    )
    assert line.startswith("A='two words' SGLANG_OPT_FP8_WO_A_GEMM=1 sglang ")


def test_render_argv_can_show_auto_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    from sgl_cli.server import process

    captured: dict[str, Any] = {}

    def fake(binary, model, arguments=None, **_kw):  # noqa: ANN001
        captured.update(arguments or {})
        return [binary, "--model-path", model]

    monkeypatch.setattr(process, "build_serve_command", fake)
    argform.render_argv("/m", {}, binary="sglang", enable_metrics=True)
    assert captured["--enable-metrics"] is True


# ------------------------------------------- 真 unified_prompt + 假 inquirer


def _drive_real_prompt(
    monkeypatch: pytest.MonkeyPatch, picks: list[str]
) -> list[tuple[str, list[str]]]:
    """让表单走**真的** :func:`unified_prompt`，只把 inquirer 换成记日志的假渲染。

    ``Script`` 那套把 ``unified_prompt`` 整个换掉了，于是「标签在表单里带样式、
    交给 inquirer 前必须剥掉、返回值还得是原标签」这条链没人端到端看过一眼 ——
    真机上露出的正是这条链断掉的样子（``模型  [dim]0/44[/dim]``）。
    """
    from sgl_cli.ui import navigation

    asked: list[tuple[str, list[str]]] = []

    def fake_prompt(questions, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        question = questions[0]
        asked.append((question.message, list(question.choices)))
        needle = picks.pop(0)
        match = next((choice for choice in question.choices if needle in choice), None)
        assert match is not None, f"没有选项含 {needle!r}：{question.choices}"
        return {question.name: match}

    monkeypatch.setattr(navigation.inquirer, "prompt", fake_prompt)
    return asked


def test_group_navigation_through_the_real_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    """分组屏 → 组内选参数 → 选值 → 两次完成，全程屏幕无标签、下标不错位。"""
    asked = _drive_real_prompt(monkeypatch, ["模型", "--dtype", "bfloat16", "返回", "改好了"])

    result = argform.browse_arguments({}, title="编辑参数 · test")

    assert result == {"--dtype": "bfloat16"}
    for message, choices in asked:
        assert "[dim]" not in message and "[/dim]" not in message, message
        for choice in choices:
            assert "[dim]" not in choice and "[/dim]" not in choice, choice
    # 表头那行小字得还在（剥标签不能把信息一起剥掉）
    assert "编辑参数 · test" in asked[0][0]
    assert "5 条参数" in asked[0][0] and "sglang 1.0.0" in asked[0][0]
    # 「哪组已经填过」的星标与计数也在，剥标签没把它们一起剥掉
    # （第一屏还没填过东西，星标是回填之后那一屏才亮起来的）
    assert any("★ 模型  1/3" in choice for _msg, choices in asked for choice in choices)


# ------------------------------------------------------ 档位里的参数删得掉（真机回归）
#
# 用户在真机上要删官方高配格带进来的 4 条 ``--speculative-*``。布尔/choice 类
# 的「不设置」本来就躺在选项里；int/文本类原来只有一个回填现值的输入框 ——
# 删除必须是**方向键选得到的选项**。让用户记一个 ``-`` 哨兵已经违背这个工具的
# 立意；指望空行更不行：``prompt_text`` 空输入原样回填默认值（下面钉死）。


def _num_info() -> ArgumentInfo:
    return ArgumentInfo(
        flag="--speculative-num-steps", type="int", group="advanced", help="投机步数"
    )


def _text_info() -> ArgumentInfo:
    return ArgumentInfo(flag="--reasoning-parser", type="str", group="advanced")


def test_unset_is_a_selectable_option(monkeypatch: pytest.MonkeyPatch) -> None:
    """已设值的 int 参数：「取消设置」是屏幕上选得到的选项，不靠任何暗号。"""
    script = Script(t("argform.unset_action"))
    _patch_ui(monkeypatch, script)
    assert argform.edit_argument(_num_info(), 3) is None
    assert t("argform.unset_action") in script.choices(0)


def test_unset_is_a_selectable_option_for_text(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Script(t("argform.unset_action"))
    _patch_ui(monkeypatch, script)
    assert argform.edit_argument(_text_info(), "auto") is None


def test_change_value_goes_to_the_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """选「改值」才进输入框，且默认就停在这项：改数字 = 回车 + 敲新值。"""
    script = Script(t("argform.change_value"), "5")
    _patch_ui(monkeypatch, script)
    assert argform.edit_argument(_num_info(), 3) == 5
    assert script.asked[0][0] == "value_action"
    assert script.asked[1][0] == "text"


def test_back_from_action_menu_keeps_the_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """动作菜单里返回 = 什么都不改（和表单其它屏的返回一致）。"""
    script = Script(BACK)
    _patch_ui(monkeypatch, script)
    assert argform.edit_argument(_num_info(), 3) is argform._KEEP


def test_untouched_field_goes_straight_to_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """还没设过的参数不需要动作菜单，选中就直接输值（少一层无意义屏）。"""
    script = Script("4")
    _patch_ui(monkeypatch, script)
    assert argform.edit_argument(_num_info(), None) == 4
    assert script.asked[0][0] == "text"


def test_dash_still_clears_from_the_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """老手在输入框直接敲 - 也照样清空（快捷通路）；发现性由上面的选项负责。"""
    script = Script(t("argform.change_value"), "-")
    _patch_ui(monkeypatch, script)
    assert argform.edit_argument(_num_info(), 3) is None


def test_negative_number_is_not_the_clear_token(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Script(t("argform.change_value"), "-5")
    _patch_ui(monkeypatch, script)
    info = ArgumentInfo(flag="--page-size", type="int", group="advanced")
    assert argform.edit_argument(info, 3) == -5


def test_empty_line_still_unsets_when_nothing_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    """没设过的参数没有默认值可回填，空回车仍是「不设置」。"""
    script = Script("")
    _patch_ui(monkeypatch, script)
    assert argform.edit_argument(_num_info(), None) is None


def test_prompt_text_empty_input_echoes_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """钉死这个坑：有默认值时空回车返回的是默认值，不是空串。

    「空行 = 清空」对已有值的参数永远不可达，所以删除走看得见的选项
    （``test_unset_is_a_selectable_option``）。
    """
    from sgl_cli.ui import common

    monkeypatch.setattr("builtins.input", lambda: "")
    assert common.prompt_text("x", default="3", allow_empty=True) == "3"


# ------------------------------------------------ sglang 升级后参数表要跟上去（真机回归）


def test_upgraded_sglang_resyncs_the_table(browse, sync_env, monkeypatch) -> None:
    """本机 sglang 从 1.0.0 换成分支版（Qwen4 PR），表还记着 1.0.0 → 自动重拉。

    真机：用户要「sglang 一更新就能跑」。版本漂移到旧表上 = 新参数不在表里、
    删掉的还勾得到，承诺就在这断。
    """
    import sgl_cli.config.sync as sync_mod

    _stub_manager(monkeypatch, "synced")  # StubSchema.sglang_version == "1.0.0"
    monkeypatch.setattr(argform, "_is_executable", lambda _b: True)
    monkeypatch.setattr(sync_mod, "_probe_version", lambda _b: "1.1.0.dev0")
    browse(Script(BACK))
    assert sync_env.synced_with == ["/opt/venv/bin/sglang"]


def test_same_sglang_version_keeps_the_table(browse, sync_env, monkeypatch) -> None:
    """版本对得上就别重拉：参数表同步一次要跑 sglang --help，不能白跑。"""
    import sgl_cli.config.sync as sync_mod

    _stub_manager(monkeypatch, "synced")
    monkeypatch.setattr(argform, "_is_executable", lambda _b: True)
    monkeypatch.setattr(sync_mod, "_probe_version", lambda _b: "1.0.0")
    browse(Script(BACK))
    assert sync_env.synced_with == []


def test_unprobeable_version_keeps_the_table(browse, sync_env, monkeypatch) -> None:
    """版本探不到就不动表 —— 旧表好过没有表，更不能陷入反复同步。"""
    import sgl_cli.config.sync as sync_mod

    _stub_manager(monkeypatch, "synced")
    monkeypatch.setattr(argform, "_is_executable", lambda _b: True)
    monkeypatch.setattr(sync_mod, "_probe_version", lambda _b: None)
    browse(Script(BACK))
    assert sync_env.synced_with == []
