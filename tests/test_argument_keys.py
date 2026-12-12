"""参数键形态归一：``--set tp-size=4`` 得真的能下发到 sglang。

（回归背景）``parse_assignments`` / ``parse_passthrough`` 会把键里的前导 ``--``
削掉存成 ``tp-size``，而参数表以 ``--tp-size`` 为键 —— ``get_argument_info``
查不到就走 ``_naive_cli`` 原样下发，于是 sglang 收到一个裸词 ``tp-size 4``，
argparse 直接报错、服务起不来。菜单里提示的 ``mem_fraction_static=0.85``
（下划线）同样中招。``sgl profile edit`` 另有两条回归：parser 只给 ``create``
注册了 ``--set``，于是 ``edit`` 一律 AttributeError。
"""

from __future__ import annotations

import pytest

from sgl_cli.cli.output import parse_assignments, parse_passthrough
from sgl_cli.config.schemas import get_schema_manager, normalize_flag


class TestNormalizeFlag:
    @pytest.mark.parametrize(
        "raw",
        ["tp-size", "--tp-size", "tp_size", "--tp_size", "  tp-size  ", "-tp-size"],
    )
    def test_all_spellings_collapse_to_one(self, raw):
        assert normalize_flag(raw) == "--tp-size"

    def test_empty_key_is_left_alone(self):
        assert normalize_flag("  ") == ""


class TestBuildCliArgs:
    def test_known_argument_accepts_every_spelling(self):
        mgr = get_schema_manager()
        for key in ("tp-size", "tp_size", "--tp-size"):
            assert mgr.build_cli_args({key: 4}) == ["--tp-size", "4"], key

    def test_unknown_argument_still_gets_its_dashes(self):
        # 归一前这里下发的是裸词 "totally-made-up"，sglang 一定拒收
        assert get_schema_manager().build_cli_args({"totally-made-up": 3}) == [
            "--totally-made-up",
            "3",
        ]

    def test_none_value_is_dropped_not_stringified(self):
        assert get_schema_manager().build_cli_args({"--tp-size": None}) == []

    def test_bool_flag_omitted_when_false(self):
        assert get_schema_manager().build_cli_args({"enable_metrics": False}) == []


class TestParserSide:
    def test_assignments_store_canonical_keys(self):
        got = parse_assignments(["tp-size=4", "mem_fraction_static=0.9", "--dtype=auto"])
        assert got == {"--tp-size": 4, "--mem-fraction-static": 0.9, "--dtype": "auto"}

    def test_passthrough_stores_canonical_keys(self):
        got = parse_passthrough(["--tp-size", "4", "--enable-metrics"])
        assert got == {"--tp-size": 4, "--enable-metrics": True}

    def test_mixed_spellings_collapse_to_one_key(self):
        got = parse_assignments(["tp-size=4", "--tp_size=8"])
        assert got == {"--tp-size": 8}


# --------------------------------------------------------------------- CLI 层


@pytest.fixture
def run(tmp_path):
    """在临时配置目录里跑完整 CLI，返回 rc。"""
    from sgl_cli.cli import main
    from sgl_cli.config import reset_config_singleton

    def _run(*argv: str) -> int:
        return main(["--config-dir", str(tmp_path), *argv])

    yield _run
    reset_config_singleton()


def _profile(run, name: str):
    """取回落盘的档位；不存在就当场失败，免得断言落在 None 上。"""
    from sgl_cli.config import get_config

    prof = get_config().profile_store.get(name)
    assert prof is not None, f"档位不存在：{name}"
    return prof


class TestProfileEdit:
    def test_edit_updates_one_argument_and_keeps_others(self, run):
        assert run("profile", "create", "t1", "--model", "/m/Q", "--set", "tp-size=4") == 0
        assert run("profile", "edit", "t1", "--set", "tp-size=8") == 0
        prof = _profile(run, "t1")
        assert prof.arguments == {"--tp-size": 8}

    def test_edit_without_any_flag_is_a_no_op(self, run):
        # 回归：args.overrides 不存在时这里曾经 AttributeError → rc 1
        assert run("profile", "create", "t2", "--model", "/m/Q", "--set", "dtype=auto") == 0
        assert run("profile", "edit", "t2") == 0
        assert _profile(run, "t2").arguments == {"--dtype": "auto"}

    def test_edit_model_flag_replaces_path_without_becoming_an_argument(self, run):
        assert run("profile", "create", "t3", "--model", "/m/old", "--set", "tp-size=2") == 0
        assert run("profile", "edit", "t3", "--model", "/m/new") == 0
        prof = _profile(run, "t3")
        assert prof.model_path == "/m/new"
        assert "--model-path" not in prof.arguments and "model_path" not in prof.arguments

    def test_edit_renames_description(self, run):
        assert run("profile", "create", "t4", "--model", "/m", "--description", "旧") == 0
        assert run("profile", "edit", "t4", "--description", "新") == 0
        assert _profile(run, "t4").description == "新"

    def test_edit_unknown_profile_returns_1(self, run):
        assert run("profile", "edit", "不存在", "--set", "tp-size=1") == 1

    def test_edit_builtin_overrides_instead_of_duplicating(self, run):
        # 内置档位存 ``--tp-size``，--set 给的是 tp-size：不归一就会并存两个键
        assert run("profile", "edit", "通用对话 32B", "--set", "tp-size=8") == 0
        prof = _profile(run, "通用对话 32B")
        assert prof.builtin is False
        tp_keys = [k for k in prof.arguments if k.endswith("tp-size")]
        assert tp_keys == ["--tp-size"]
        assert prof.arguments["--tp-size"] == 8

    def test_set_null_removes_the_argument(self, run):
        assert run("profile", "create", "t5", "--model", "/m", "--set", "tp-size=4") == 0
        assert run("profile", "edit", "t5", "--set", "tp-size=null") == 0
        prof = _profile(run, "t5")
        assert get_schema_manager().build_cli_args(prof.arguments) == []

    def test_unset_removes_arguments_with_or_without_dashes(self, run):
        # 真机场景：从官方高配格导进来，发现这台机器用不上那几条 --speculative-*
        assert (
            run(
                "profile",
                "create",
                "t7",
                "--model",
                "/m",
                "--set",
                "speculative-algorithm=NEXTN",
                "--set",
                "tp-size=2",
            )
            == 0
        )
        assert run("profile", "edit", "t7", "--unset", "speculative-algorithm") == 0
        assert _profile(run, "t7").arguments == {"--tp-size": 2}
        # 带前导 -- 的写法必须走 ``--unset=--flag``：裸写时 argparse 会把
        # ``--tp-size`` 当成下一个选项（"expected one argument"）。
        assert run("profile", "edit", "t7", "--unset=--tp-size") == 0
        assert _profile(run, "t7").arguments == {}

    def test_unset_absent_flag_is_a_fine_no_op(self, run):
        assert run("profile", "create", "t8", "--model", "/m", "--set", "tp-size=1") == 0
        assert run("profile", "edit", "t8", "--unset", "never-set") == 0
        assert _profile(run, "t8").arguments == {"--tp-size": 1}

    def test_created_profile_launches_with_dashed_flags(self, run, monkeypatch):
        # 端到端：--set 写的键最终要变成 --tp-size 而不是裸词
        from sgl_cli.server.process import build_serve_command

        assert run("profile", "create", "t6", "--model", "/m", "--set", "tp_size=4") == 0
        prof = _profile(run, "t6")
        argv = build_serve_command(
            "/opt/sglang/bin/sglang", prof.model_path, prof.arguments, use_launch_module=False
        )
        assert argv[-2:] == ["--tp-size", "4"]
