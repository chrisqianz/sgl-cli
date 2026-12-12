"""参数表的「该重拉了」：判据、边界，以及它露脸的四个地方。

契约是**只提醒，不自动同步**。``sgl schema list`` 是个「看一眼」的动作，而重拉表要
fork 一次 ``sglang serve --help``（本机几秒）—— 把这几秒藏进只读命令里是偷用户的。

另一半契约是**别编故事**：``generated_at`` 缺失或读不出时，几处界面一个字都不多说。
在没有时间的表上判它「三年没同步」比不提醒更糟。
"""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from sgl_cli.cli import main
from sgl_cli.cli.commands import menu
from sgl_cli.config.schemas import STALE_AFTER_DAYS, SchemaManager
from sgl_cli.i18n import t
from sgl_cli.system.diagnostics import EnvironmentProber, ProbeReport


def _days_ago(days: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


def _manager(
    where: Path, *, source: str, generated_at: str | None, count: int = 560
) -> SchemaManager:
    """在 ``where`` 这个配置目录里造一张表，并返回读它的 manager。

    ``generated_at=None`` 表示字段整个不存在。表必须落在 ``where`` 本身 ——
    CLI 那几条用例把同一个目录交给 ``--config-dir``，多套一层就读不到了。
    """
    config_dir = where
    config_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"source": source, "sglang_version": "1.0.0"}
    if generated_at is not None:
        meta["generated_at"] = generated_at
    payload = dict(meta)
    payload["arguments"] = {
        f"--flag-{i}": {"type": "int", "group": "advanced"} for i in range(count)
    }
    (config_dir / "sglang_arguments.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    return SchemaManager(config_dir=config_dir)


def _cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


# ------------------------------------------------------------------ 判据


def test_age_days_counts_from_generated_at(tmp_path: Path) -> None:
    schema = _manager(tmp_path, source="sync:venv", generated_at=_days_ago(23))
    assert schema.age_days() == 23


@pytest.mark.parametrize("generated_at", [None, "", "not-a-date", "2026-13-45"])
def test_age_days_is_none_when_generated_at_is_missing_or_unparsable(
    tmp_path: Path, generated_at: str | None
) -> None:
    """没有时间的表不判龄：判了就是编故事。"""
    schema = _manager(tmp_path, source="sync:venv", generated_at=generated_at)
    assert schema.age_days() is None
    assert schema.is_stale() is False


def test_age_days_never_negative_for_a_clock_skew(tmp_path: Path) -> None:
    """表比现在「新」（时钟漂/未来时间）时算 0 天，而不是负数。"""
    schema = _manager(tmp_path, source="sync:venv", generated_at=_days_ago(-5))
    assert schema.age_days() == 0


def test_fresh_synced_table_is_not_stale(tmp_path: Path) -> None:
    schema = _manager(tmp_path, source="sync:venv", generated_at=_days_ago(STALE_AFTER_DAYS - 1))
    assert schema.is_stale() is False


def test_synced_table_hits_stale_on_the_boundary(tmp_path: Path) -> None:
    schema = _manager(tmp_path, source="sync:venv", generated_at=_days_ago(STALE_AFTER_DAYS))
    assert schema.is_stale() is True


def test_bundled_table_is_never_stale_however_old(tmp_path: Path) -> None:
    """随包精简表不判超期。

    那个状态的含义是「本机没检测到 sglang」，表再怎么新也没用，而
    ``sgl schema sync`` 在没有可用 binary 时只会失败 —— 提醒一个做不到的动作是噪音。
    """
    schema = _manager(tmp_path, source="bundled baseline", generated_at=_days_ago(400))
    assert schema.age_days() == 400
    assert schema.is_stale() is False


# ------------------------------------------------------------------ 露脸处


def test_schema_list_mentions_the_staleness_only_when_stale(tmp_path: Path) -> None:
    stale = tmp_path / "stale"
    _manager(stale, source="sync:venv", generated_at=_days_ago(60))
    code, out, err = _cli("--config-dir", str(stale), "--lang", "en", "schema", "list")
    assert code == 0
    assert "60 days old" in out + err, "超期表要在结果里说一句去同步"
    assert "sgl schema sync" in out + err

    fresh = tmp_path / "fresh"
    _manager(fresh, source="sync:venv", generated_at=_days_ago(2))
    code, out, err = _cli("--config-dir", str(fresh), "--lang", "en", "schema", "list")
    assert code == 0
    assert "days old" not in out + err, "刚同步过的表不该唠叨"


def test_json_output_stays_machine_clean(tmp_path: Path) -> None:
    """``--json`` 那一份不掺提示：机器读的输出里不能混句子。"""
    stale = tmp_path / "json"
    _manager(stale, source="sync:venv", generated_at=_days_ago(90))
    code, out, _err = _cli("--config-dir", str(stale), "--lang", "en", "--json", "schema", "list")
    assert code == 0
    assert "days old" not in out, "--json 那一份不掺提示"
    # 随包底表和用户表是合并的，所以只断言「用户表真被读进来了」，不猜总数
    payload = json.loads(out)
    assert payload["count"] > 560 - 45, "用户表没被读到"
    assert any(a["flag"] == "--flag-7" for a in payload["arguments"])


class _StubSchema:
    """只带界面用得上的那一个判断；不碰真表，免得被开发机上那份的年龄左右。"""

    def __init__(self, stale: bool) -> None:
        self._stale = stale

    def is_stale(self) -> bool:
        return self._stale


def test_menu_marks_the_sync_item_when_stale(monkeypatch) -> None:
    monkeypatch.setattr(menu, "get_schema_manager", lambda: _StubSchema(False))
    plain = menu._schema_labels()
    assert plain[2] == t("menu.schema_sync"), "表不旧时三项文案不动"

    monkeypatch.setattr(menu, "get_schema_manager", lambda: _StubSchema(True))
    tagged = menu._schema_labels()
    assert tagged[2] == f"{t('menu.schema_sync')} {t('menu.schema_stale_tag')}"
    assert tagged[0] == plain[0] and tagged[1] == plain[1], "只标那一项"


def test_menu_still_routes_the_tagged_item_to_sync(monkeypatch) -> None:
    """带标记的文案也要走对分支 —— 所以按序号比，不按文案比。"""

    class _Stale:
        def is_stale(self) -> bool:
            return True

    ran: list[str] = []
    monkeypatch.setattr(menu, "get_schema_manager", lambda: _Stale())
    monkeypatch.setattr(menu, "_pick", lambda items, _m, **_kw: items[2])
    monkeypatch.setattr(menu, "_run", lambda command, ns: ran.append(ns.action) or None)
    menu._schema_flow()
    assert ran == ["sync"]

    ran.clear()
    monkeypatch.setattr(menu, "_pick", lambda items, _m, **_kw: t("menu.schema_sync"))
    menu._schema_flow()
    assert ran == ["sync"], "旧契约（未带标记的原文案）仍然走同步"


def test_table_note_shows_how_old_the_table_is(tmp_path: Path) -> None:
    from sgl_cli.ui.argform import _source_label

    fresh = _manager(tmp_path / "a", source="sync:venv", generated_at=_days_ago(3))
    stale = _manager(tmp_path / "b", source="sync:venv", generated_at=_days_ago(45))
    bundled = _manager(tmp_path / "c", source="bundled baseline", generated_at=_days_ago(45))

    assert _source_label(fresh) == t("argform.source_synced"), "刚同步的表只报来源"
    assert "3" not in _source_label(fresh)
    aged = _source_label(stale)
    assert t("argform.source_synced") in aged and "45" in aged, "过期时来源与天数都要在"
    assert _source_label(bundled) == t("argform.source_bundled")
    assert "45" not in _source_label(bundled), "底表不谈天数：它的问题是没装 sglang"


def test_prober_reports_a_warn_not_an_error(tmp_path: Path, monkeypatch) -> None:
    """超期表记 warn：它不拦启动，所以不能让整体体检变红。"""
    from sgl_cli.config import schemas as schemas_mod

    class _Stale:
        source = "sync:venv"

        def list_all_arguments(self) -> list[Any]:
            return [object()] * 560

        def age_days(self) -> int:
            return 77

        def is_stale(self) -> bool:
            return True

    monkeypatch.setattr(schemas_mod, "get_schema_manager", lambda: _Stale())
    check = EnvironmentProber._schema_check()
    assert check.name == "argument table"
    assert check.ok is False
    assert check.severity == "warn"
    assert check.fix, "不 ok 就必须给可执行动作"

    report = ProbeReport()
    report.checks.append(check)
    assert report.healthy is True, "warn 不参与 healthy 判定"


def test_prober_detail_names_count_source_and_age(tmp_path: Path, monkeypatch) -> None:
    from sgl_cli.config import schemas as schemas_mod

    schema = _manager(tmp_path, source="sync:venv", generated_at=_days_ago(4))
    monkeypatch.setattr(schemas_mod, "get_schema_manager", lambda: schema)
    check = EnvironmentProber._schema_check()
    assert check.ok is True and check.severity == "error"
    # 底表会与用户表合并，条数按表本身算，不写死
    assert str(len(schema.list_all_arguments())) in check.detail
    assert "sync:venv" in check.detail and "4d" in check.detail
