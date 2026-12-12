"""配置文件里的环境变量是否真的下发到 sglang 子进程。

官方 MoE 卸载示例常写成 ``SGLANG_OPT_FP8_WO_A_GEMM=1 python -m sglang.launch_server …``：
只抄参数会丢掉这些开关，所以导入时连 env 一起存、启动时一起下发。
本文件盯住这条链路：``Profile.environment`` → ``StartPlan`` → ``ServerProcess(env=…)``。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from sgl_cli.config.manager import ConfigManager
from sgl_cli.config.profiles import Profile
from sgl_cli.errors.base import SglangNotFoundError
from sgl_cli.server.manager import ServerManager, _child_env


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
    """端口检查与本机无关，一律放行。"""
    monkeypatch.setattr(ServerManager, "port_in_use", lambda self, port, host=None: False)
    return ServerManager(config)


class _BoomProcess:
    """假进程：记下构造参数后立刻“exec 失败”，让测试不必真的起服务。"""

    def __init__(self, command, **kwargs) -> None:  # noqa: ANN001
        self.captured = dict(kwargs, command=list(command))
        self.pid = 4321

    def start(self) -> None:
        raise FileNotFoundError("no sglang here")


@pytest.fixture
def boom(monkeypatch) -> dict[str, Any]:
    """把 ServerProcess 换成假进程，返回它收到的 kwargs。"""
    captured: dict[str, Any] = {}

    class _Recorder(_BoomProcess):
        def __init__(self, command, **kwargs) -> None:  # noqa: ANN001
            super().__init__(command, **kwargs)
            captured.update(self.captured)

    monkeypatch.setattr("sgl_cli.server.manager.ServerProcess", _Recorder)
    return captured


# ---- StartPlan 带 env ----


def test_build_plan_carries_environment(manager: ServerManager):
    plan = manager.build_plan(model_path="/models/m", environment={"SGLANG_OPT_FP8_WO_A_GEMM": "1"})
    assert plan.environment == {"SGLANG_OPT_FP8_WO_A_GEMM": "1"}


def test_build_plan_environment_defaults_to_empty(manager: ServerManager):
    assert manager.build_plan(model_path="/models/m").environment == {}


# ---- _child_env：叠加而非替换 ----


def test_child_env_none_when_empty_so_child_inherits():
    """空 env 必须传 None：``Popen(env={})`` 会把子进程环境清空。"""
    assert _child_env({}) is None
    assert _child_env(None) is None


def test_child_env_merges_over_the_parent():
    env = _child_env({"SGLANG_CACHE_DIR": "/tmp/cache"})
    assert env is not None
    assert env["SGLANG_CACHE_DIR"] == "/tmp/cache"
    # 丢掉 PATH / HOME 会让 sglang 起不来，必须继承
    assert env["PATH"] == os.environ["PATH"]


def test_child_env_stringifies_values():
    """手改 JSON 常把 ``--paged-experts-host-memory-gb: 45`` 写成数字，得能下发。"""
    env = _child_env({"GB": 45, "RATIO": 0.8, "ON": True})
    assert env is not None
    assert env["GB"] == "45"
    assert env["RATIO"] == "0.8"
    assert env["ON"] == "True"


# ---- 整条链路 ----


def test_start_passes_merged_environment_to_the_process(manager: ServerManager, boom):
    with pytest.raises(SglangNotFoundError):
        manager.start(model_path="/models/m", wait_ready=False, environment={"A": "1"})
    assert boom["env"]["A"] == "1"
    assert boom["env"]["PATH"] == os.environ["PATH"]
    assert boom["log_file"]  # 日志文件照旧


def test_start_without_environment_passes_none(manager: ServerManager, boom):
    with pytest.raises(SglangNotFoundError):
        manager.start(model_path="/models/m", wait_ready=False)
    assert boom["env"] is None


def test_start_keeps_argv_untouched_by_environment(manager: ServerManager, boom):
    """回归护栏：env 只是附带，不该改动 argv。"""
    with pytest.raises(SglangNotFoundError):
        manager.start(
            model_path="/models/m",
            host="0.0.0.0",
            port=31000,
            wait_ready=False,
            environment={"A": "1"},
        )
    argv = " ".join(boom["command"])
    assert "--host 0.0.0.0" in argv and "--port 31000" in argv
    assert "SGLANG" not in argv


# ---- 存盘往返 ----


def test_profile_roundtrips_environment(tmp_path: Path):
    """存盘再读回来，env 不能丢（否则导入的功能等于没做）。"""
    store = ConfigManager(config_dir=tmp_path / "cfg")
    store.save_profile(
        Profile(
            name="official_demo",
            model_path="/models/m",
            arguments={"--enable-paged-experts": True},
            environment={"SGLANG_CACHE_DIR": "/tmp/paged"},
        )
    )
    back = ConfigManager(config_dir=tmp_path / "cfg").get_profile("official_demo")
    assert back is not None
    assert back.environment == {"SGLANG_CACHE_DIR": "/tmp/paged"}


def test_profile_without_environment_stays_empty(tmp_path: Path):
    store = ConfigManager(config_dir=tmp_path / "cfg")
    store.save_profile(Profile(name="plain", model_path="/models/m"))
    back = ConfigManager(config_dir=tmp_path / "cfg").get_profile("plain")
    assert back is not None and back.environment == {}


# ---- CLI 编辑链路：env 不能被 --set 顺手清掉 ----


@pytest.fixture
def cli(tmp_path: Path):
    from sgl_cli.cli import main
    from sgl_cli.config import reset_config_singleton

    def _run(*argv: str) -> tuple[int, str]:
        import io
        from contextlib import redirect_stderr, redirect_stdout

        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(["--config-dir", str(tmp_path / "cfg"), "--lang", "en", *argv])
        return code, out.getvalue() + err.getvalue()

    yield _run
    reset_config_singleton()


def test_edit_preserves_environment(cli) -> None:
    assert (
        cli("profile", "create", "moe", "--model", "/m/Q", "--env", "A=1", "--env", "B=2")[0] == 0
    )
    code, text = cli("profile", "edit", "moe", "--set", "tp-size=4")
    assert code == 0, text

    back = _reload_profile(cli, "moe")
    assert back is not None
    assert back.environment == {"A": "1", "B": "2"}
    assert back.arguments == {"--tp-size": 4}


def test_edit_can_add_and_remove_environment(cli) -> None:
    assert cli("profile", "create", "moe2", "--model", "/m/Q", "--env", "OLD=1")[0] == 0
    code, text = cli(
        "profile",
        "edit",
        "moe2",
        "--env",
        "NEW=2",
        "--unset-env",
        "OLD",
    )
    assert code == 0, text
    back = _reload_profile(cli, "moe2")
    assert back is not None
    assert back.environment == {"NEW": "2"}


def test_profile_show_lists_environment(cli) -> None:
    assert cli("profile", "create", "shown", "--model", "/m/Q", "--env", "SGL=1")[0] == 0
    code, text = cli("profile", "show", "shown")
    assert code == 0
    assert "env · SGL" in text and "1" in text


def _reload_profile(cli, name: str):  # noqa: ANN001
    from sgl_cli.config import get_config

    return get_config().get_profile(name)
