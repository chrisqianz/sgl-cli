"""参数分层与「能不能拿来拦人」的判定（L2）。

钉四件事：

* 同步层必须把 ``importance`` 写进表里 —— 只靠读表时临时推断，同步表与随包表
  会给出两套排序；
* 排序要「常用在前」，``--tp-size`` 不能排在 ``--aaa-…`` 后面；
* 只有真同步过的大表才有资格拒绝启动（内置那 45 条会误伤官方新参数）；
* 拼写门禁先查参数表：``--log-level`` 是 sglang 的真参数，不是 ``--log-file``
  的拼写错误。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from sgl_cli.cli import _reject_typoed_serve_flags
from sgl_cli.config.schemas import ArgumentInfo, SchemaManager
from sgl_cli.config.sync import _merge, importance_of
from sgl_cli.server.manager import _schema_is_trusted


def _write_table(directory: Path, arguments: dict[str, Any], *, source: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "sglang_arguments.json"
    path.write_text(
        json.dumps({"source": source, "sglang_version": "1.0.0", "arguments": arguments}),
        encoding="utf-8",
    )
    return path


# ------------------------------------------------------------- 同步层写分层


def test_merge_marks_a_new_parallel_flag_as_critical() -> None:
    entry = _merge("--tp-size", {"type": "int", "group": "parallel", "help": "x"}, None, None)
    assert entry["importance"] == "critical"


def test_merge_marks_an_unknown_toggle_as_expert() -> None:
    entry = _merge(
        "--enable-paged-experts", {"type": "bool", "group": "advanced", "help": "x"}, None, None
    )
    assert entry["importance"] == "expert"


def test_merge_keeps_bundled_importance() -> None:
    bundled = {"arguments": {"--dtype": {"importance": "normal"}}}
    entry = _merge("--dtype", {"type": "str", "group": "model", "help": "x"}, bundled, None)
    assert entry["importance"] == "normal"


def test_importance_of_follows_the_critical_list() -> None:
    assert importance_of("--mem-fraction-static", "schedule") == "critical"
    assert importance_of("--dtype", "model") == "critical"
    assert importance_of("--schedule-policy", "schedule") == "high"
    assert importance_of("--lora-adapter-path", "lora") == "normal"
    assert importance_of("--enable-anything", "advanced") == "expert"


# --------------------------------------------------------------- 排序常用在前


def test_common_arguments_sort_before_alphabetical_noise(tmp_path: Path) -> None:
    _write_table(
        tmp_path,
        {
            "--aaa-obscure-toggle": {"type": "bool", "group": "advanced", "help": "rare"},
            "--tp-size": {"type": "int", "group": "parallel", "help": "tensor parallel"},
        },
        source="sync: sglang serve --help",
    )
    schema = SchemaManager(config_dir=tmp_path)
    flags = [info.flag for info in schema.list_all_arguments()]
    # 随包那份基线表也会合进来，所以这里只判「我们关心的两条谁在前」
    assert flags.index("--tp-size") < flags.index("--aaa-obscure-toggle")
    assert "--tp-size" in [info.flag for info in schema.get_critical_arguments()]


def test_importance_is_filled_in_for_tables_without_the_field(tmp_path: Path) -> None:
    """老表没有 ``importance`` 也要能分层，否则「常用在前」在这台机器上失效。"""
    _write_table(
        tmp_path,
        {"--tp-size": {"type": "int", "group": "parallel", "help": "x"}},
        source="bundled baseline",
    )
    schema = SchemaManager(config_dir=tmp_path)
    assert schema.get_argument_info("--tp-size").importance == "critical"
    assert schema.get_argument_info("--tp-size").flag == "--tp-size"


# ------------------------------------------------------------------ 可信判定


def test_a_synced_big_table_is_trusted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    arguments = {
        f"--flag-{index}": {"type": "str", "group": "advanced", "help": "x"} for index in range(210)
    }
    _write_table(tmp_path, arguments, source="sync: /opt/venv/bin/sglang serve --help")
    monkeypatch.setattr(
        "sgl_cli.config.schemas.get_schema_manager", lambda: SchemaManager(config_dir=tmp_path)
    )
    assert _schema_is_trusted() is True


def test_the_bundled_short_list_never_blocks(tmp_path: Path, monkeypatch) -> None:
    """随包快照也带 sync 字样，但只有 45 条，拿它拦人等于误伤官方新参数。"""
    _write_table(
        tmp_path,
        {f"--flag-{i}": {"type": "str", "group": "advanced"} for i in range(45)},
        source="bundled baseline (run `sgl sync` against an installed sglang)",
    )
    monkeypatch.setattr(
        "sgl_cli.config.schemas.get_schema_manager", lambda: SchemaManager(config_dir=tmp_path)
    )
    assert _schema_is_trusted() is False


# ---------------------------------------------------------- 拼写门禁先查表


@pytest.fixture(autouse=True)
def _serve_options_registered() -> None:
    """``serve_option_strings()`` 要先建过一次 parser 才有内容。"""
    from sgl_cli.cli.parser import build_parser

    build_parser()


def test_real_sglang_flag_that_looks_like_ours_is_allowed(capsys) -> None:
    """``--log-level`` 与 ``--log-file`` 只差一点，但它确实是 sglang 的参数。"""
    _reject_typoed_serve_flags(["--log-level", "debug"])
    assert "log-file" not in capsys.readouterr().out


def test_a_genuine_typo_of_our_own_flag_still_exits() -> None:
    with pytest.raises(SystemExit):
        _reject_typoed_serve_flags(["--dryrun"])


def test_unknown_argument_table_does_not_swallow_typos(monkeypatch) -> None:
    class _NoTable:
        def validate_argument_name(self, _flag: str) -> bool:
            raise RuntimeError("table unreadable")

    monkeypatch.setattr("sgl_cli.config.schemas.get_schema_manager", lambda: _NoTable())
    with pytest.raises(SystemExit):
        _reject_typoed_serve_flags(["--dryrun"])


def test_effective_importance_of_dataclass_defaults_to_normal() -> None:
    """没写分层的 ArgumentInfo 默认 normal，由 UI 侧按规则现算。"""
    assert ArgumentInfo(flag="--whatever").importance == "normal"


# ------------------------------------------------------------ 同步产物的形状


def _fake_help(flags: list[str]) -> str:
    lines = ["usage: sglang serve [-h] ...", "", "options:"]
    for flag in flags:
        lines.append(f"  {flag}  (int)  help text for {flag} (default: 1)")
        lines.append("")
    return "\n".join(lines)


def test_synced_table_is_self_describing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """同步产物必须自带 ``importance`` 与可识别的 ``source``。

    这两样是 UI 分层与「能不能拿来拦人」的唯一依据：少了 importance，500 多条
    参数只能按字母序翻；少了 source 里的 sync 字样，同步过的表也永远不被信任。
    """
    from types import SimpleNamespace

    from sgl_cli.config import sync

    flags = ["--tp-size", "--mem-fraction-static", "--schedule-policy"] + [
        f"--zzz-option-{index}" for index in range(210)
    ]
    monkeypatch.setattr(
        sync.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(stdout=_fake_help(flags), stderr="", returncode=0),
    )
    target = tmp_path / "sglang_arguments.json"
    result = sync.sync_arguments(target, sglang="sglang")
    assert result.error is None, result.error

    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["source"].startswith("sync:")
    assert all("importance" in entry for entry in payload["arguments"].values())
    assert payload["arguments"]["--tp-size"]["importance"] == "critical"
    assert payload["arguments"]["--zzz-option-1"]["importance"] == "expert"

    monkeypatch.setattr(
        "sgl_cli.config.schemas.get_schema_manager", lambda: SchemaManager(config_dir=tmp_path)
    )
    assert _schema_is_trusted() is True
