"""未知参数的门禁：参数表是提醒，不是路障。

内置参数表只有几十条，官方新参数（``--enable-paged-experts`` 那一整族）它根本不认识。
直接拒绝启动的话，``sgl import`` 导进来的官方 MoE 配置一个也跑不起来 —— 那是本项目的主路径。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from sgl_cli.config.manager import ConfigManager
from sgl_cli.errors.base import UnknownArgumentError
from sgl_cli.server.manager import ServerManager, _schema_is_trusted

PAGED = "--enable-paged-experts"
TYPO = "--definitely-not-an-arg"

# 本机那份参数表是 ``sgl schema sync`` 出来的，认不认识 ``--enable-paged-experts``
# 取决于同步时用的哪个 sglang —— 这一整文件必须自带一张表，否则同一句断言
# 在开发机上绿、在装了新 sglang 的机器上红。
_KNOWN = {"--tp-size", "--host", "--port", "--model-path", "--model-impl", "--enable-metrics"}


class _FixedTable:
    """只认 ``_KNOWN`` 那几个参数的参数表。"""

    source = "synced-test"

    #: 用来断言「拦与提醒都要给出能照抄的候选」
    _GUESSES = {"--definitely-not-an-arg": "--tp-size"}

    def list_all_arguments(self) -> list[str]:
        return sorted(_KNOWN)

    def unknown_arguments(self, arguments: dict) -> list[str]:  # noqa: ANN001
        from sgl_cli.config.schemas import normalize_flag

        return [key for key in arguments if normalize_flag(key) not in _KNOWN]

    def suggest_flag(self, flag: str) -> str | None:  # noqa: ANN001
        from sgl_cli.config.schemas import normalize_flag

        return self._GUESSES.get(normalize_flag(flag))

    def build_cli_args(self, arguments: dict) -> list[str]:  # noqa: ANN001
        out: list[str] = []
        for key, value in arguments.items():
            if value is False or value is None:
                continue
            out.append(key if str(key).startswith("--") else f"--{key}")
            if value is not True:
                out.append(str(value))
        return out


@pytest.fixture(autouse=True)
def _fixed_table(monkeypatch):
    monkeypatch.setattr("sgl_cli.config.schemas.get_schema_manager", lambda: _FixedTable())


@pytest.fixture
def config(tmp_path: Path) -> ConfigManager:
    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    cfg.load()
    binary = tmp_path / "venv" / "bin" / "sglang"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)  # discovery 用 os.access(X_OK) 判定可用性，没执行位会被正当拒掉
    cfg.set("sglang.binary", str(binary))
    return cfg


@pytest.fixture
def manager(config: ConfigManager, monkeypatch) -> ServerManager:
    monkeypatch.setattr(ServerManager, "port_in_use", lambda self, port, host=None: False)
    return ServerManager(config)


@pytest.fixture
def trusted(monkeypatch):
    """假装本地表是 ``sgl schema sync`` 过的（549 条那种）。"""
    monkeypatch.setattr("sgl_cli.server.manager._schema_is_trusted", lambda: True)


@pytest.fixture
def stale(monkeypatch):
    """假装只有内置那份小表：这时候谁都不该被拦。"""
    monkeypatch.setattr("sgl_cli.server.manager._schema_is_trusted", lambda: False)


def _warning_texts(plan) -> str:  # noqa: ANN001
    return " | ".join(plan.warnings)


# ---- 用户手敲的：表可信时才拦 ----


def test_explicit_typo_is_blocked_when_table_trusted(manager, trusted):
    with pytest.raises(UnknownArgumentError) as excinfo:
        manager.build_plan(model_path="/m", arguments={TYPO: True})
    assert excinfo.value.details["flags"] == [TYPO]


def test_explicit_typo_only_warns_when_table_is_stale(manager, stale):
    """表本身过期时没资格拦人：让 sglang 自己判，我们只提示去 sync。"""
    plan = manager.build_plan(model_path="/m", arguments={TYPO: True})
    assert any("schema sync" in w for w in plan.warnings)
    assert TYPO in plan.command  # 参数照样下发，权威是 sglang


# ---- 配置文件来的：永远只警告 ----


def test_profile_flag_passes_with_trusted_table(manager, trusted):
    plan = manager.build_plan(model_path="/m", arguments={PAGED: True}, from_profile=[PAGED])
    assert PAGED in plan.command
    assert any("argument table" in w for w in plan.warnings)
    assert plan.unknown_arguments == [PAGED]  # 看板还得看得见


def test_profile_flag_passes_with_stale_table(manager, stale):
    plan = manager.build_plan(model_path="/m", arguments={PAGED: True}, from_profile=[PAGED])
    assert PAGED in plan.command


def test_profile_keys_may_be_written_without_dashes(manager, trusted):
    """手写的 profiles.json 里键可能不带 ``--``，一样算「来自配置文件」。"""
    plan = manager.build_plan(
        model_path="/m", arguments={PAGED: True}, from_profile=["enable_paged_experts"]
    )
    assert PAGED in plan.command


def test_mixed_profile_and_typo_blocks_only_the_typo(manager, trusted):
    with pytest.raises(UnknownArgumentError) as excinfo:
        manager.build_plan(
            model_path="/m",
            arguments={PAGED: True, TYPO: True},
            from_profile=[PAGED],
        )
    assert excinfo.value.details["flags"] == [TYPO]


# ---- 正常参数不该有噪音 ----


def test_known_flags_add_no_table_warning(manager, trusted):
    plan = manager.build_plan(model_path="/m", arguments={"--tp-size": 2})
    assert not any("argument table" in w for w in plan.warnings)
    assert plan.unknown_arguments == []


# ---- 提醒与拦截都要给「能照抄的那一个」 ----


def test_warning_includes_did_you_mean(manager, stale):
    """只说「不认识」等于把 argparse 的报错搬回来：还得告诉用户该写什么。"""
    plan = manager.build_plan(model_path="/m", arguments={TYPO: True})
    assert any("did you mean --tp-size" in w for w in plan.warnings), plan.warnings


def test_blocked_error_carries_suggestion(manager, trusted):
    with pytest.raises(UnknownArgumentError) as excinfo:
        manager.build_plan(model_path="/m", arguments={TYPO: True})
    assert excinfo.value.details["suggestions"] == {TYPO: "--tp-size"}
    assert "--tp-size" in str(excinfo.value)


# ---- 表读不出来时不许影响启动 ----


def test_unknown_flags_swallows_broken_table(monkeypatch):
    """表读不出来时不许影响启动：``_unknown_flags`` 自己吞掉异常。

    只直接调它：``build_plan`` 下游拼命令时还要用同一张表，从那里抛异常
    属于另一个契约，不该混进来。
    """
    from sgl_cli.server.manager import _unknown_flags

    def _boom():
        raise RuntimeError("table is garbage")

    monkeypatch.setattr("sgl_cli.config.schemas.get_schema_manager", _boom)
    assert _unknown_flags({TYPO: True}) == []


class _StubSchema:
    def __init__(self, *, source: str, keys: int) -> None:
        self.source = source
        self._keys = keys

    def list_all_arguments(self) -> list[Any]:
        return [object()] * self._keys


def _install(monkeypatch, schema: Any) -> None:
    """不管是桩还是真 ``SchemaManager``，只要能读 ``source`` 与参数表就行。"""
    monkeypatch.setattr("sgl_cli.config.schemas.get_schema_manager", lambda: schema)


def test_synced_and_large_table_is_trusted(monkeypatch):
    _install(monkeypatch, _StubSchema(source="synced-1.0.0", keys=549))
    assert _schema_is_trusted() is True


def test_synced_but_tiny_table_is_not_trusted(monkeypatch):
    """内置兜底表也是从 sglang 同步出来的快照，``source`` 里带 sync。

    只看 ``source`` 就会拿 45 条的小表去拦人 —— 官方新参数全被判成拼写错误，
    这才是「导进来的官方配置跑不起来」的真因。
    """
    _install(monkeypatch, _StubSchema(source="synced-1.0.0", keys=45))
    assert _schema_is_trusted() is False


def test_large_but_unsynced_table_is_not_trusted(monkeypatch):
    _install(monkeypatch, _StubSchema(source="user", keys=549))
    assert _schema_is_trusted() is False


def test_shipped_bundled_table_does_not_authorize_blocking(monkeypatch):
    """拿**仓库里真那份**兜底表跑一遍，免得只有桩能过。"""
    from sgl_cli.config.schemas import SchemaManager

    _install(monkeypatch, SchemaManager())
    assert _schema_is_trusted() is False


def test_unreadable_table_is_not_trusted(monkeypatch):
    def _boom():
        raise RuntimeError("no file")

    monkeypatch.setattr("sgl_cli.config.schemas.get_schema_manager", _boom)
    assert _schema_is_trusted() is False
