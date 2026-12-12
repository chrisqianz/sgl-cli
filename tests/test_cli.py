"""CLI 入口与参数解析的行为测试。

全部用临时配置目录，避免碰用户真实配置。
"""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from sgl_cli.cli import EXIT_OK, EXIT_USAGE, main
from sgl_cli.cli.commands import DISPATCH
from sgl_cli.cli.parser import build_parser


def run(*argv: str) -> tuple[int, str, str]:
    """跑一次 CLI，返回 (退出码, stdout, stderr)。

    约定：机器读（JSON）只走 stdout；人读提示走 stdout，错误走 stderr，
    所以断言文案时通常看 ``out + err``。
    """
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def both(out: str, err: str) -> str:
    return out + err


@pytest.fixture
def cfg(tmp_path: Path) -> list[str]:
    """固定英文界面 + 临时配置目录，让断言可以直接核对文案。"""
    return ["--config-dir", str(tmp_path / "cfg"), "--lang", "en"]


# ------------------------------------------------------------------ 解析


def test_parser_accepts_leading_global_flags() -> None:
    args = build_parser().parse_args(["--lang", "en", "--json", "list", "--watch"])
    assert args.lang == "en" and args.json is True and args.watch is True


def test_parser_keeps_lang_when_subcommand_parsed() -> None:
    """子解析器的 default 不能把父层的 --lang 抹掉。"""
    args = build_parser().parse_args(["--lang", "en", "system", "info"])
    assert args.lang == "en"


def test_parser_json_after_subcommand() -> None:
    args = build_parser().parse_args(["list", "--json"])
    assert args.json is True


def test_parser_json_before_subcommand() -> None:
    args = build_parser().parse_args(["--json", "profile", "list"])
    assert args.json is True


def test_parser_rejects_unknown_lang() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--lang", "fr", "list"])


def test_every_dispatch_target_has_a_parser_command() -> None:
    """DISPATCH 与 parser 的子命令必须一一对应（status 是 list 的别名）。"""
    import argparse

    parser = build_parser()
    subs = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    names = {choice.dest for choice in subs._choices_actions}
    assert set(DISPATCH) == names | {"menu"} or set(DISPATCH) == names
    assert "status" in DISPATCH and DISPATCH["status"] is DISPATCH["list"]


# ------------------------------------------------------------------ 退出码


def test_unknown_command_exits_usage(cfg: list[str]) -> None:
    code, _, err = run(*cfg, "not-a-command")
    assert code == EXIT_USAGE
    assert "usage:" in err.lower()


def test_no_command_shows_help(cfg: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(""))  # 非 tty → 打印帮助
    code, out, _ = run(*cfg)
    assert code == EXIT_USAGE
    assert "usage: sgl" in out


def test_version_flag(cfg: list[str]) -> None:
    code, out, _ = run(*cfg, "--version")
    assert code == 0
    assert "sgl" in out.lower() or "." in out


# ------------------------------------------------------------------ 功能路径


def test_profile_create_and_json_roundtrip(cfg: list[str]) -> None:
    code, _, _ = run(
        *cfg, "profile", "create", "demo", "--model", "/models/Qwen", "--set", "tp-size=2"
    )
    assert code == EXIT_OK

    code, out, _ = run(*cfg, "--json", "profile", "list")
    assert code == EXIT_OK
    payload = json.loads(out)
    names = [p["name"] for p in payload["profiles"]]
    assert "demo" in names

    code, out, _ = run(*cfg, "--json", "profile", "show", "demo")
    payload = json.loads(out)
    assert payload["model_path"] == "/models/Qwen"
    # 键带前导 --：参数表以 --tp-size 为键，不带 -- 的写法会被下游当成裸词下发
    # （旧断言写的就是 "tp-size"，等于把那个 bug 给钉住了）。
    assert payload["arguments"]["--tp-size"] == 2  # 参数表会做类型转换


def test_profile_duplicate_defaults_to_copy_suffix(cfg: list[str]) -> None:
    run(*cfg, "profile", "create", "base", "--model", "/m")
    code, _, _ = run(*cfg, "profile", "duplicate", "base")
    assert code == EXIT_OK
    code, out, _ = run(*cfg, "--json", "profile", "list")
    assert "base-copy" in [p["name"] for p in json.loads(out)["profiles"]]


def test_deleting_a_builtin_profile_says_why(cfg: list[str]) -> None:
    """内置档位删不动时，要说清「它是出厂默认」并给出可抄的下一步。

    审计 M3：这里以前一律报 ``Profile not found`` —— 可它明明在
    ``profile list`` 里、``show`` 也打得开，用户只会认为档位坏了。
    """
    code, out, _ = run(*cfg, "--json", "profile", "list")
    assert code == EXIT_OK
    builtin = [p["name"] for p in json.loads(out)["profiles"] if p.get("builtin")]
    assert builtin, "内置档位应当随包发布"
    name = builtin[0]

    code, out, err = run(*cfg, "profile", "delete", name)
    text = " ".join(both(out, err).split())
    assert code == 1, text
    assert name in text
    assert "profile duplicate" in text and "--to" in text
    assert "not found" not in text.lower()
    # 没被误删：还在表里
    code, out, _ = run(*cfg, "--json", "profile", "list")
    assert name in [p["name"] for p in json.loads(out)["profiles"]]


def test_profile_create_without_model_fails(cfg: list[str]) -> None:
    code, _, err = run(*cfg, "profile", "create", "broken")
    assert code != 0
    assert "model path" in err.lower()


def test_config_set_and_unset(cfg: list[str]) -> None:
    code, _, _ = run(*cfg, "config", "set", "server.defaults.port", "30010")
    assert code == EXIT_OK
    text = (Path(cfg[1]) / "config.yaml").read_text(encoding="utf-8")
    assert "30010" in text

    code, _, _ = run(*cfg, "config", "unset", "server.defaults.port")
    assert code == EXIT_OK


def test_config_reset_keeps_backup(cfg: list[str]) -> None:
    run(*cfg, "config", "set", "server.defaults.port", "30011")
    code, _, _ = run(*cfg, "config", "reset")
    assert code == EXIT_OK
    assert (Path(cfg[1]) / "config.yaml.bak").exists()


def test_schema_show_accepts_name_without_dashes(cfg: list[str]) -> None:
    """参数表以 ``--flag`` 为键，用户习惯省掉前导短横线。"""
    code, _, _ = run(*cfg, "schema", "show", "tp-size")
    assert code == EXIT_OK


def test_schema_show_unknown(cfg: list[str]) -> None:
    code, _, err = run(*cfg, "schema", "show", "no-such-flag")
    assert code != 0
    assert "No such argument" in err


def test_list_json_is_machine_readable(cfg: list[str]) -> None:
    code, out, err = run(*cfg, "list", "--json")
    assert code == EXIT_OK
    assert json.loads(out)["servers"] == []
    # 人读信息不得污染 stdout
    assert "No running" not in out


def test_logs_without_file_fails_cleanly(cfg: list[str]) -> None:
    code, out, err = run(*cfg, "logs", "39999")
    assert code != 0
    assert "No log file" in both(out, err)


def test_dashboard_without_server_gives_hint(cfg: list[str]) -> None:
    code, out, err = run(*cfg, "dashboard", "--once", "39999")
    assert code != 0
    text = both(out, err)
    assert "No reachable SGLang server" in text and "sgl serve" in text


def test_lang_set_persists(cfg: list[str]) -> None:
    code, _, _ = run(*cfg, "lang", "set", "en")
    assert code == EXIT_OK
    assert "en" in (Path(cfg[1]) / "config.yaml").read_text(encoding="utf-8")


def test_lang_set_rejects_unknown(cfg: list[str]) -> None:
    code, out, err = run(*cfg, "lang", "set", "de")
    assert code != 0
    assert "Unsupported language" in both(out, err)


def test_serve_without_model_explains_next_step(cfg: list[str]) -> None:
    code, out, err = run(*cfg, "serve")
    assert code != 0
    text = both(out, err)
    assert "Missing model path" in text
    assert "sgl model scan" in text  # 提示下一步怎么做


def test_json_mode_keeps_stdout_machine_readable(cfg: list[str]) -> None:
    code, out, _ = run(*cfg, "--json", "profile", "create", "j1", "--model", "/m")
    assert code == EXIT_OK
    assert json.loads(out)["name"] == "j1"
    # 人读文本（✓ / ✗）不得出现在 stdout
    assert "✓" not in out and "✗" not in out


def test_status_is_alias_of_list(cfg: list[str]) -> None:
    code, out, _ = run(*cfg, "status", "--json")
    assert code == EXIT_OK
    assert json.loads(out)["servers"] == []
