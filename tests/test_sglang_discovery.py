"""sglang 可执行文件自动发现。

用户诉求（原话大意）：「我在 sgl-cli 的 venv 里安装了 sglang 就应该自动捕获」，
不该先去 Settings 里手填路径。这里同时锁住两条回归：

1. 发现顺序：当前解释器（venv）同目录 → PATH；
2. ``_merge_defaults`` 会把 ``sglang.binary`` 的默认值 ``"sglang"`` 填进内存，
   曾经让「没配置」被判成「已配置」，发现分支永远跑不到 —— 靠
   :meth:`ConfigManager.authored` 区分，必须有测试钉住。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from sgl_cli.config import ConfigManager
from sgl_cli.system import discovery


def _make_exe(path: Path, version: str = "9.9.9") -> Path:
    """造一个能执行的假 sglang（打印版本号，方便 doctor 探针一起测）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\necho sglang {version}\n", encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.fixture
def venv(tmp_path, monkeypatch):
    """假 venv：``bin/python`` + 空的 PATH，解释器指过去。

    PATH 指到一个不存在的目录，保证 venv 那一级没命中时结果就是 ``None``，
    不会被开发机上真的 sglang 干扰。
    """
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "python").write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "executable", str(bin_dir / "python"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    return bin_dir


class TestFindSglang:
    def test_finds_binary_next_to_interpreter(self, venv):
        exe = _make_exe(venv / "sglang")
        assert discovery.find_sglang() == str(exe)

    def test_skips_non_executable(self, venv):
        _make_exe(venv / "sglang")
        (venv / "sglang").chmod(0o644)
        assert discovery.find_sglang() is None

    def test_directory_is_not_a_candidate(self, venv):
        (venv / "sglang").mkdir()
        assert discovery.find_sglang() is None

    def test_falls_back_to_path(self, venv, tmp_path):
        exe = _make_exe(tmp_path / "empty-bin" / "sglang")
        assert discovery.find_sglang() == str(exe)

    def test_venv_wins_over_path(self, venv, tmp_path):
        mine = _make_exe(venv / "sglang")
        _make_exe(tmp_path / "empty-bin" / "sglang")
        assert discovery.find_sglang() == str(mine)

    def test_prefer_venv_off_skips_venv(self, venv):
        _make_exe(venv / "sglang")
        assert discovery.find_sglang(prefer_venv=False) is None

    def test_missing_everywhere_returns_none(self, venv):
        """环境里没装也不能抛异常 —— doctor 要靠它报"未找到"。"""
        assert discovery.find_sglang() is None

    def test_bin_dir_is_interpreter_dir(self, venv):
        assert discovery.interpreter_bin_dir() == venv
        assert [p.name for p in discovery.venv_candidates()] == list(discovery._CANDIDATE_NAMES)


class TestConfigBinary:
    def test_default_value_does_not_block_discovery(self, tmp_path, venv):
        """回归：默认值 ``sglang`` 被合进内存后，发现分支永远跑不到。"""
        exe = _make_exe(venv / "sglang")
        cfg = ConfigManager(config_dir=tmp_path / "cfg")
        assert cfg.get("sglang.binary") == "sglang"  # 默认值照旧，别的消费点依赖它
        assert cfg.authored("sglang.binary") is None
        assert cfg.get_sglang_binary() == str(exe)
        assert cfg.sglang_binary_is_auto() is True

    def test_explicit_value_wins(self, tmp_path, venv):
        _make_exe(venv / "sglang")
        cfg = ConfigManager(config_dir=tmp_path / "cfg")
        cfg.set("sglang.binary", "/opt/mine/sglang")
        assert cfg.get_sglang_binary() == "/opt/mine/sglang"
        assert cfg.sglang_binary_is_auto() is False

    def test_explicit_bare_name_is_honoured(self, tmp_path, venv):
        """用户真就想用 PATH 上的 ``sglang`` 时，别被 venv 里那个顶掉。"""
        _make_exe(venv / "sglang")
        cfg = ConfigManager(config_dir=tmp_path / "cfg")
        cfg.set("sglang.binary", "sglang")
        assert cfg.get_sglang_binary() == "sglang"
        assert cfg.sglang_binary_is_auto() is False

    def test_explicit_empty_keeps_doctor_hint_branch(self, tmp_path, venv):
        """显式置空仍返回 ``""``，让 ``build_plan`` 那条 doctor 建议分支能触发。"""
        _make_exe(venv / "sglang")
        cfg = ConfigManager(config_dir=tmp_path / "cfg")
        cfg.set("sglang.binary", "")
        assert cfg.get_sglang_binary() == ""
        assert cfg.sglang_binary_is_auto() is False

    def test_unset_goes_back_to_auto(self, tmp_path, venv):
        """``config unset`` 走 ``set(key, None)``，得回到自动发现。"""
        exe = _make_exe(venv / "sglang")
        cfg = ConfigManager(config_dir=tmp_path / "cfg")
        cfg.set("sglang.binary", "/opt/mine/sglang")
        cfg.set("sglang.binary", None)
        assert cfg.get_sglang_binary() == str(exe)
        assert cfg.sglang_binary_is_auto() is True

    def test_survives_reload(self, tmp_path, venv):
        """另起一个 ConfigManager（等价于重开进程）结论要一致。"""
        exe = _make_exe(venv / "sglang")
        ConfigManager(config_dir=tmp_path / "cfg").load()
        fresh = ConfigManager(config_dir=tmp_path / "cfg")
        assert fresh.get_sglang_binary() == str(exe)
        assert fresh.sglang_binary_is_auto() is True

    def test_nothing_found_falls_back_to_bare_name(self, tmp_path, venv):
        cfg = ConfigManager(config_dir=tmp_path / "cfg")
        assert cfg.get_sglang_binary() == "sglang"
        assert cfg.sglang_binary_is_auto() is False

    def test_authored_only_sees_written_keys(self, tmp_path, venv):
        cfg = ConfigManager(config_dir=tmp_path / "cfg")
        cfg.set("ui.refresh_ms", 900)
        assert cfg.authored("ui.refresh_ms") == 900
        assert cfg.authored("ui.language") is None  # 只来自默认值
        assert cfg.authored("nope.deeper.deeper") is None


class TestMenuShowsResolvedBinary:
    """菜单里这项显示的是"实际会执行的文件"，不是配置字串。"""

    def test_auto_detected_label(self, tmp_path, venv, use_language):
        from sgl_cli.cli.commands import menu

        use_language("zh")
        exe = _make_exe(venv / "sglang")
        cfg = ConfigManager(config_dir=tmp_path / "cfg")
        assert menu._current(cfg, "sglang.binary", "text") == f"{exe} · 自动发现"

    def test_manual_label(self, tmp_path, venv, use_language):
        from sgl_cli.cli.commands import menu

        use_language("zh")
        _make_exe(venv / "sglang")
        cfg = ConfigManager(config_dir=tmp_path / "cfg")
        cfg.set("sglang.binary", "/opt/mine/sglang")
        assert menu._current(cfg, "sglang.binary", "text") == "/opt/mine/sglang · 已手动设置"

    def test_explicit_empty_shows_placeholder(self, tmp_path, venv, use_language):
        from sgl_cli.cli.commands import menu

        use_language("zh")
        cfg = ConfigManager(config_dir=tmp_path / "cfg")
        cfg.set("sglang.binary", "")
        assert menu._current(cfg, "sglang.binary", "text") == "—"

    def test_stub_config_without_helpers_still_works(self, use_language):
        """测试桩/老对象没有新钩子时不能炸（getattr 兜底）。"""

        class _Stub:
            def __init__(self) -> None:
                self.values = {"sglang.binary": "/opt/stub/sglang"}

            def get(self, path, default=None):
                return self.values.get(path, default)

        from sgl_cli.cli.commands import menu

        use_language("zh")
        assert menu._current(_Stub(), "sglang.binary", "text").startswith("/opt/stub/sglang")


class TestDoctorReportsSource:
    def test_auto_source_is_tagged(self, tmp_path, venv, use_language):
        from sgl_cli.system import diagnostics

        use_language("zh")
        exe = _make_exe(venv / "sglang")
        prober = diagnostics.EnvironmentProber()
        info = prober._probe_sglang(str(exe), source="auto")
        assert info["version"] == "9.9.9"  # sglang 1.0.0 只吐 usage 时不该显示那坨
        assert info["source"] == "auto"
        detail = diagnostics.EnvironmentProber._sglang_check(info).detail
        assert detail == f"9.9.9 · {exe} · 自动发现"

    def test_configured_source_is_tagged(self, tmp_path, venv, use_language):
        from sgl_cli.system import diagnostics

        use_language("zh")
        exe = _make_exe(venv / "sglang")
        info = diagnostics.EnvironmentProber()._probe_sglang(str(exe), source="config")
        assert "按配置" in diagnostics.EnvironmentProber._sglang_check(info).detail

    def test_usage_only_version_falls_back_to_none(self, monkeypatch):
        """sglang 1.0.0 的 ``--version`` 只打 usage —— 不能当版本号显示在 doctor 里。"""
        from types import SimpleNamespace

        from sgl_cli.system import diagnostics

        monkeypatch.setattr(
            diagnostics.subprocess,
            "run",
            lambda *a, **k: SimpleNamespace(
                stdout="usage: sglang [-h] {serve,generate,version} ...", stderr=""
            ),
        )
        assert diagnostics.EnvironmentProber._version_from_command("/any/sglang") is None
