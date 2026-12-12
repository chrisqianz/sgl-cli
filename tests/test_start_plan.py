"""``build_plan`` 的启动前校验：sglang 找不到时给的建议必须真能执行。

``get_sglang_binary()`` 曾经无条件 ``or "sglang"``，于是「没配置 binary」那条分支
成了死代码，带 ``sgl system doctor`` 的建议永远见不到；而 ``SglangNotFoundError``
又因 ``hint`` 重复传参直接 TypeError。两个缺陷叠在一起 = 用户只会看到
``Unexpected error``。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sgl_cli.config.manager import ConfigManager
from sgl_cli.errors.base import SglangNotFoundError
from sgl_cli.server.manager import ServerManager


@pytest.fixture
def config(tmp_path: Path) -> ConfigManager:
    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    cfg.load()
    return cfg


@pytest.fixture
def manager(config: ConfigManager) -> ServerManager:
    return ServerManager(config)


@pytest.fixture(autouse=True)
def _no_real_sglang(monkeypatch):
    """把自动发现关掉：这些测试测的是配置与组装计划，不能被开发机上
    装没装 sglang 影响（远端 venv 里有 sglang 时，默认值会变成绝对路径）。"""
    from sgl_cli.system import discovery

    monkeypatch.setattr(discovery, "find_sglang", lambda **kw: None)


# ---- get_sglang_binary ----


def test_binary_defaults_to_name_on_path(config: ConfigManager):
    assert config.get_sglang_binary() == "sglang"


def test_binary_uses_discovered_path_when_unconfigured(config: ConfigManager, monkeypatch):
    """没配置且能自己找到（venv 里装了）→ 直接用那个文件，不必用户手填。"""
    from sgl_cli.system import discovery

    monkeypatch.setattr(discovery, "find_sglang", lambda **kw: "/opt/venv/bin/sglang")
    assert config.get_sglang_binary() == "/opt/venv/bin/sglang"
    assert config.sglang_binary_is_auto() is True


def test_explicit_empty_binary_is_honoured(config: ConfigManager):
    config.set("sglang.binary", "")
    assert config.get_sglang_binary() == ""


def test_whitespace_only_binary_is_treated_as_empty(config: ConfigManager):
    config.set("sglang.binary", "   ")
    assert config.get_sglang_binary() == ""


def test_configured_path_is_preserved(config: ConfigManager):
    config.set("sglang.binary", "/opt/venv/bin/sglang")
    assert config.get_sglang_binary() == "/opt/venv/bin/sglang"


# ---- build_plan：找不到 sglang ----


def test_unconfigured_binary_suggests_doctor(config: ConfigManager):
    config.set("sglang.binary", "")
    with pytest.raises(SglangNotFoundError) as excinfo:
        ServerManager(config).build_plan(model_path="/models/x")
    hint = excinfo.value.hint
    assert hint is not None, "这条建议是用户唯一能跟着做的下一步，不能为空"
    assert "sgl system doctor" in hint
    assert "sgl config set sglang.binary" in hint


def test_missing_binary_suggests_doctor_and_config(config: ConfigManager, tmp_path: Path):
    config.set("sglang.binary", str(tmp_path / "nope" / "sglang"))
    with pytest.raises(SglangNotFoundError) as excinfo:
        ServerManager(config).build_plan(model_path="/models/x")
    hint = excinfo.value.hint
    assert hint is not None
    assert "sgl system doctor" in hint and "sgl config set" in hint
    assert excinfo.value.exit_code == 4


# ---- build_plan：正常路径 ----


def test_plan_enables_metrics_by_default(config: ConfigManager, tmp_path: Path, monkeypatch):
    binary = _fake_binary(tmp_path)
    config.set("sglang.binary", str(binary))
    monkeypatch.setattr(ServerManager, "port_in_use", lambda self, port, host=None: False)
    plan = ServerManager(config).build_plan(model_path="/models/x", port=31313)
    assert plan.arguments.get("--enable-metrics") is True
    assert plan.metrics_enabled is True
    assert plan.port == 31313
    assert plan.command[:2] == [str(binary), "serve"]


def test_plan_can_disable_metrics_with_warning(config: ConfigManager, tmp_path: Path, monkeypatch):
    binary = _fake_binary(tmp_path)
    config.set("sglang.binary", str(binary))
    monkeypatch.setattr(ServerManager, "port_in_use", lambda self, port, host=None: False)
    plan = ServerManager(config).build_plan(
        model_path="/models/x", enable_metrics=False, port=31314
    )
    assert "--enable-metrics" not in plan.arguments
    assert any("metrics" in w for w in plan.warnings)


def test_plan_rejects_unknown_arguments(config: ConfigManager, tmp_path: Path, monkeypatch):
    """手敲的未知参数在**表可信**时直接拦下（拼写错误高发的就是这条路）。

    不 patch 就得看开发机上那份参数表脸色：内置兜底表只 45 条，按策略不该拦。
    「表不可信时只警告」的对应契约在 ``tests/test_unknown_argument_gate.py``。
    """
    binary = _fake_binary(tmp_path)
    config.set("sglang.binary", str(binary))
    monkeypatch.setattr(ServerManager, "port_in_use", lambda self, port, host=None: False)
    monkeypatch.setattr("sgl_cli.server.manager._schema_is_trusted", lambda: True)
    from sgl_cli.errors.base import UnknownArgumentError

    with pytest.raises(UnknownArgumentError) as excinfo:
        ServerManager(config).build_plan(
            model_path="/models/x", arguments={"--definitely-not-an-arg": True}
        )
    assert excinfo.value.details["flags"] == ["--definitely-not-an-arg"]


def _fake_binary(tmp_path: Path) -> Path:
    """造一个存在的“sglang 可执行文件”，只为了让存在性检查通过。"""
    binary = tmp_path / "venv" / "bin" / "sglang"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)  # discovery 用 os.access(X_OK) 判定可用性，没执行位会被正当拒掉
    return binary


# ---- build_plan：host/port 必须真下发给 sglang ----


def _flag_values(argv: list[str], flag: str) -> list[str]:
    """取出 ``--flag value`` 里的 value（可能出现多次，用来查重复下发）。"""
    return [argv[i + 1] for i, tok in enumerate(argv) if tok == flag]


def test_plan_forwards_host_and_port(config: ConfigManager, tmp_path: Path, monkeypatch):
    """回归：host/port 以前只用来算 base_url，sglang 还在监听默认 30000，
    于是 ``sgl serve --port 30001`` 在 30001 等一个不存在的服务。"""
    config.set("sglang.binary", str(_fake_binary(tmp_path)))
    monkeypatch.setattr(ServerManager, "port_in_use", lambda self, port, host=None: False)
    plan = ServerManager(config).build_plan(model_path="/models/x", host="0.0.0.0", port=31315)
    assert _flag_values(plan.command, "--host") == ["0.0.0.0"]
    assert _flag_values(plan.command, "--port") == ["31315"]
    assert (plan.host, plan.port) == ("0.0.0.0", 31315)


def test_plan_honours_port_from_arguments(config: ConfigManager, tmp_path: Path, monkeypatch):
    """profile 里写了 --port：照它下发，并把 plan.port 拉齐，不然看板连错端口。"""
    config.set("sglang.binary", str(_fake_binary(tmp_path)))
    monkeypatch.setattr(ServerManager, "port_in_use", lambda self, port, host=None: False)
    plan = ServerManager(config).build_plan(
        model_path="/models/x", arguments={"--port": 31999, "--host": "127.0.0.1"}
    )
    assert plan.port == 31999
    assert _flag_values(plan.command, "--port") == ["31999"], "不能下发两次 --port"


def test_cli_port_beats_profile_port(config: ConfigManager, tmp_path: Path, monkeypatch):
    """优先级：命令行 --port > profile 里的 --port > 配置默认。"""
    config.set("sglang.binary", str(_fake_binary(tmp_path)))
    monkeypatch.setattr(ServerManager, "port_in_use", lambda self, port, host=None: False)
    plan = ServerManager(config).build_plan(
        model_path="/models/x", port=31320, arguments={"--port": 31999}
    )
    assert plan.port == 31320
    assert _flag_values(plan.command, "--port") == ["31320"]


def test_legacy_underscore_key_counts_as_explicit(
    config: ConfigManager, tmp_path: Path, monkeypatch
):
    """手写的 profiles.json 可能是不带 -- 的旧形态，不能当作“没写过”。"""
    config.set("sglang.binary", str(_fake_binary(tmp_path)))
    monkeypatch.setattr(ServerManager, "port_in_use", lambda self, port, host=None: False)
    plan = ServerManager(config).build_plan(model_path="/models/x", arguments={"port": "31888"})
    assert plan.port == 31888
    assert _flag_values(plan.command, "--port") == ["31888"]


def test_bad_port_value_gives_human_error(config: ConfigManager, tmp_path: Path, monkeypatch):
    from sgl_cli.errors.base import SglCliError

    config.set("sglang.binary", str(_fake_binary(tmp_path)))
    monkeypatch.setattr(ServerManager, "port_in_use", lambda self, port, host=None: False)
    with pytest.raises(SglCliError, match="--port must be an integer"):
        ServerManager(config).build_plan(model_path="/models/x", arguments={"--port": "abc"})


# ---- 进程内单例必须跟着活动配置目录走 ----


def _swap_config(tmp_path: Path, name: str) -> ConfigManager:
    from sgl_cli.config.manager import reset_config_singleton, set_config

    reset_config_singleton()
    config = ConfigManager(config_dir=tmp_path / name)
    config.load()
    config.set("sglang.binary", str(_fake_binary(tmp_path / name)))
    set_config(config)
    return config


def test_get_server_manager_follows_the_active_config_dir(tmp_path: Path, monkeypatch):
    """``get_server_manager()`` 以前只判 ``is None``：第一个配置目录把单例钉死，
    同一进程里换目录的调用继续拿旧配置。菜单和看板就在一个进程里跑命令，
    这正是「binary 明明配了却说不存在」的来处。"""
    from sgl_cli.config.manager import reset_config_singleton
    from sgl_cli.server.manager import get_server_manager, reset_server_manager

    monkeypatch.setattr(ServerManager, "port_in_use", lambda self, port, host=None: False)
    monkeypatch.setattr("sgl_cli.server.manager._manager", None, raising=False)
    reset_server_manager()
    try:
        _swap_config(tmp_path, "a")
        first = get_server_manager()
        assert first.config.config_dir == tmp_path / "a"

        _swap_config(tmp_path, "b")
        second = get_server_manager()
        assert second is not first
        assert second.config.config_dir == tmp_path / "b"

        # 同一目录仍然复用，别每次 new 一个
        assert get_server_manager() is second
    finally:
        reset_server_manager()
        reset_config_singleton()


def test_running_server_keeps_its_manager(tmp_path: Path, monkeypatch):
    """服务在跑时不换单例 —— 换了就把 handle 丢成一个没人管的进程。"""
    from sgl_cli.config.manager import reset_config_singleton
    from sgl_cli.server.manager import get_server_manager, reset_server_manager

    monkeypatch.setattr(ServerManager, "handle", property(lambda self: object()))
    monkeypatch.setattr("sgl_cli.server.manager._manager", None, raising=False)
    reset_server_manager()
    try:
        _swap_config(tmp_path, "a")
        first = get_server_manager()

        _swap_config(tmp_path, "b")
        assert get_server_manager() is first
    finally:
        reset_server_manager()
        reset_config_singleton()


def test_handle_carries_start_warnings():
    """真启动（不是 ``--dry-run``）时也得看得到提醒。

    以前 warnings 只留在 ``StartPlan`` 上，启动后没人再读它 —— 「参数表不认识
    ``--enable-paged-experts``」这类话就只有 dry-run 用户听得见。
    """
    from typing import Any, cast

    from sgl_cli.server.manager import ServerHandle

    class _Process:
        logs = None  # LogSource 构造时只是存下它

    class _Client:
        pass

    def _handle(**kwargs: Any) -> ServerHandle:
        base = dict(
            process=cast(Any, _Process()),
            client=cast(Any, _Client()),
            base_url="http://127.0.0.1:30000",
            model_path="/models/x",
            started_at=0.0,
        )
        base.update(kwargs)
        return ServerHandle(**base)

    assert _handle(warnings=["table says no"]).warnings == ["table says no"]
    assert _handle().warnings == []  # 没有提醒时是空列表，不是 None


# ------------------------------------------------- 启动失败的话术与归因（真机回归）


def test_still_running_is_not_reported_as_exited() -> None:
    """``exit=None`` 曾被打印成「exited before becoming ready」——误导。"""
    from sgl_cli.server.manager import _start_failure_message

    assert "did not become ready within 60s" in _start_failure_message(None, 60)
    assert "still running" in _start_failure_message(None, 60)
    assert _start_failure_message(1, 60) == "sglang exited before becoming ready (exit=1)"


def test_signal_death_says_killed_not_exited() -> None:
    """真机：co-tenant 占卡 → worker CUDA OOM → sglang watchdog `kill_process_tree` → 我们只看到 -9。

    「exited (exit=-9)」把被杀说成体面退出。信号致死要说死法，并指路看日志上文。
    """
    from sgl_cli.server.manager import _start_failure_message

    msg = _start_failure_message(-9, 300)
    assert "killed by signal 9" in msg
    assert "watchdog" in msg and "host-RAM" in msg


def test_unknown_architecture_points_at_sglang_not_transformers() -> None:
    """真机现场：day-0 Qwen4 权重 + 旧 sglang → transformers 报「不认识架构」。

    这句话会把用户引去升 transformers，而 sglang 锁 ``transformers==``；缺的是
    sglang 的版本。归因表必须把方向掰回来。
    """
    from sgl_cli.server.manager import _attribute_start_failure

    tail = (
        "ValueError: The checkpoint you are trying to load has model type "
        "`qwen4_moe` but Transformers does not recognize this architecture. "
        "You can update Transformers with the command `pip install --upgrade transformers`"
    )
    hint = _attribute_start_failure(tail)
    assert hint is not None
    assert "cookbook" in hint and "do NOT 'pip install --upgrade transformers'" in hint


def test_oom_points_at_lowering_memory_knobs() -> None:
    from sgl_cli.server.manager import _attribute_start_failure

    hint = _attribute_start_failure("torch.cuda.OutOfMemoryError: CUDA out of memory. Tried...")
    assert hint and "mem-fraction-static" in hint
    # 真机最常见的一种其实是别人占着卡：话术要让人先看 nvidia-smi
    assert "nvidia-smi" in hint


def test_unrelated_failure_gets_no_fake_hint() -> None:
    from sgl_cli.server.manager import _attribute_start_failure

    assert _attribute_start_failure("some other noise") is None


def test_exit_code_reports_real_code_of_dead_child(tmp_path) -> None:
    """子进程崩了，``exit_code`` 必须当场给出真退出码。

    旧实现里 ``_exit_code`` 只在 ``_finalize`` 落一次 —— manager 在崩溃后立刻读
    拿到 ``None``，屏幕上就是那句 ``exited before becoming ready (exit=None)``。
    """
    import sys
    import time

    from sgl_cli.server.logs import LogBuffer
    from sgl_cli.server.process import ServerProcess

    proc = ServerProcess(
        [sys.executable, "-c", "import sys; sys.exit(3)"],
        name="exit-code-check",
        log_buffer=LogBuffer(maxlen=10),
        log_file=tmp_path / "x.log",
    )
    proc.start()
    deadline = time.time() + 5
    while proc.running and time.time() < deadline:
        time.sleep(0.05)
    assert not proc.running
    assert proc.exit_code == 3
