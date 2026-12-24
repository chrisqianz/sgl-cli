"""随包参数表对 sglang 1.0.1 的适配（2026-12-22 发布）。

1.0.1 的 breaking changes 集中在四处：``--schedule-policy`` 删了 ``priority``
（改用 ``--enable-priority-scheduling``）、LoRA 三个参数改名、DWDP 改名、
``--enable-shared-experts-attn-tp`` 弃用改整数新名，以及强制 torch 2.15 /
CUDA 13.4。本文件钉住随包表与 doctor 的对应行为；本机没装 sglang 时
``sgl sync`` 仍是权威来源，这里只保证兜底表不误导。
"""

from __future__ import annotations

import json
from pathlib import Path

from sgl_cli.config.schemas import SchemaManager
from sgl_cli.system.diagnostics import EnvironmentProber, _version_tuple

_NEW_FLAGS = {
    "--max-host-loras": "int",
    "--max-device-loras": "int",
    "--device-lora-eviction-policy": "str",
    "--dense-dwdp-size": "int",
    "--shared-experts-tp-size": "int",
    "--enable-priority-scheduling": "bool",
    "--admin-api-key": "str",
    "--allow-private-media-hosts": "bool",
    "--training-free-loop": "str",
    "--flashinfer-allreduce-fusion-backend": "str",
}


def test_bundled_table_targets_sglang_101() -> None:
    schema = SchemaManager()  # 随包那份，不依赖本机同步
    assert schema.sglang_version == "1.0.1"
    assert len(schema.list_all_arguments()) == 55


def test_schedule_policy_drops_priority_and_defaults_to_fcfs() -> None:
    info = SchemaManager().get_argument_info("--schedule-policy")
    assert info is not None
    assert info.default == "fcfs"
    assert info.choices is not None
    for removed in ("priority", "dfs", "weight"):
        assert removed not in info.choices
    for kept in ("fcfs", "lof", "dfs-weight", "shortest-prefill-first", "uniboost"):
        assert kept in info.choices


def test_new_101_flags_present_with_upstream_defaults() -> None:
    schema = SchemaManager()
    for flag, type_ in _NEW_FLAGS.items():
        info = schema.get_argument_info(flag)
        assert info is not None, flag
        assert info.type == type_, flag
    device_loras = schema.get_argument_info("--max-device-loras")
    eviction = schema.get_argument_info("--device-lora-eviction-policy")
    private_media = schema.get_argument_info("--allow-private-media-hosts")
    priority = schema.get_argument_info("--enable-priority-scheduling")
    assert device_loras is not None and device_loras.default == 8
    assert eviction is not None and eviction.default == "lru"
    assert private_media is not None and private_media.default is False
    assert priority is not None and priority.default is False


def test_quantization_and_load_format_gain_101_choices() -> None:
    schema = SchemaManager()
    quant_info = schema.get_argument_info("--quantization")
    load_info = schema.get_argument_info("--load-format")
    assert quant_info is not None and load_info is not None
    quant = quant_info.choices or []
    for choice in ("nvfp4_online", "modelopt_fp8", "modelopt_mixed", "mxfp8"):
        assert choice in quant
    loads = load_info.choices or []
    assert "expert_pack" in loads


def test_deprecated_renames_resolve_to_new_names() -> None:
    schema = SchemaManager()
    pairs = {
        "--kda-dwdp-size": "--dense-dwdp-size",
        "--max-loaded-loras": "--max-host-loras",
        "--max-loras-per-batch": "--max-device-loras",
        "--lora-eviction-policy": "--device-lora-eviction-policy",
    }
    for old, new in pairs.items():
        assert schema.resolve_flag(old) == new, old
        resolved = schema.get_argument_info(old)
        assert resolved is not None and resolved.flag == new, old
        assert schema.unknown_arguments({old: 1}) == [], old
    # 值语义不变：编译 argv 直接出新名，不再带弃用警告的那条旧 flag
    assert schema.build_cli_args({"--max-loaded-loras": 32}) == ["--max-host-loras", "32"]


def test_deprecated_bool_flag_suggests_int_name_without_rewriting() -> None:
    """``--enable-shared-experts-attn-tp`` 是布尔开关，新名要整数：只建议，不自动改写。"""
    schema = SchemaManager()
    assert schema.suggest_flag("--enable-shared-experts-attn-tp") == "--shared-experts-tp-size"
    assert schema.get_argument_info("--enable-shared-experts-attn-tp") is None


def test_old_table_does_not_invent_renamed_flag(tmp_path: Path, monkeypatch) -> None:
    """同步自老版本 sglang 时旧名才是主名，新名不在表里别凭空造别名。

    只留用户那份表（不并随包表），验证登记守卫：canonical 不在表里时
    ``--max-loaded-loras`` 仍解析为它自己，而不是凭空指向不存在的新名。
    """
    directory = tmp_path / "cfg"
    directory.mkdir(parents=True)
    (directory / "sglang_arguments.json").write_text(
        json.dumps({"arguments": {"--max-loaded-loras": {"type": "int", "group": "lora"}}}),
        encoding="utf-8",
    )
    schema = SchemaManager(config_dir=directory)
    monkeypatch.setattr(schema, "_candidate_paths", lambda: [directory / "sglang_arguments.json"])
    old_info = schema.get_argument_info("--max-loaded-loras")
    assert old_info is not None and old_info.flag == "--max-loaded-loras"
    assert schema.get_argument_info("--max-host-loras") is None


def test_python_check_warns_when_torch_too_old_for_sglang_101() -> None:
    python = {
        "version": "3.12.4",
        "executable": "/venv/bin/python",
        "has_torch": True,
        "torch_version": "2.9.1",
    }
    check = EnvironmentProber._python_check(python, {"version": "1.0.1"})
    assert check.severity == "warn" and check.ok
    assert "2.15" in check.detail and "cu134" in check.fix


def test_python_check_stays_quiet_for_new_torch_or_old_sglang() -> None:
    python = {
        "version": "3.12.4",
        "executable": "/venv/bin/python",
        "has_torch": True,
        "torch_version": "2.15.0+cu134",
    }
    assert EnvironmentProber._python_check(python, {"version": "1.0.1"}).severity == "error"
    python["torch_version"] = "2.9.1"
    # 装的是旧版 sglang 时，torch 2.9 完全合法，不该提醒
    assert EnvironmentProber._python_check(python, {"version": "0.4.0"}).severity == "error"
    assert EnvironmentProber._python_check(python, None).severity == "error"


def test_version_tuple_parses_local_suffixes() -> None:
    assert _version_tuple("2.15.0+cu134") == (2, 15, 0)
    assert _version_tuple("1.0.1") == (1, 0, 1)
    assert _version_tuple(None) is None
    assert _version_tuple("unknown") is None
