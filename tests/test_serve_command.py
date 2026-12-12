"""``build_serve_command`` must launch sglang with *sglang's* interpreter.

``python -m sglang.launch_server`` used ``sys.executable`` — sgl-cli's own venv.
Since sglang 1.0.0 needs Python >= 3.11 while sgl-cli also runs on 3.9+, the two
often live in different environments, and the spawned child then died with
``ModuleNotFoundError: No module named 'sglang'``.
"""

from __future__ import annotations

import sys

import pytest

from sgl_cli.server.process import build_serve_command, interpreter_for_binary


@pytest.fixture()
def fake_venv(tmp_path):
    """一个假的 ``venv/bin/{sglang,python}`` 布局。"""
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "sglang").write_text("#!/bin/sh\n")
    (bin_dir / "python").write_text("#!/bin/sh\n")
    return bin_dir


def test_absolute_binary_uses_its_own_venv_python(fake_venv):
    assert interpreter_for_binary(str(fake_venv / "sglang")) == str(fake_venv / "python")


def test_python3_only_venv_is_accepted(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sglang").write_text("#!/bin/sh\n")
    (bin_dir / "python3").write_text("#!/bin/sh\n")
    assert interpreter_for_binary(str(bin_dir / "sglang")) == str(bin_dir / "python3")


def test_unknown_interpreter_falls_back_to_current_one(tmp_path):
    lonely = tmp_path / "sglang"
    lonely.write_text("#!/bin/sh\n")
    assert interpreter_for_binary(str(lonely)) == sys.executable


def test_bare_name_resolved_via_path(monkeypatch, fake_venv):
    import shutil

    monkeypatch.setattr(shutil, "which", lambda name: str(fake_venv / name))
    assert interpreter_for_binary("sglang") == str(fake_venv / "python")


def test_bare_name_not_on_path_falls_back(monkeypatch):
    import shutil

    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert interpreter_for_binary("sglang-not-installed") == sys.executable


def test_launch_module_command_does_not_use_our_interpreter(fake_venv):
    cmd = build_serve_command(str(fake_venv / "sglang"), "/models/Qwen", use_launch_module=True)
    assert cmd[:4] == [str(fake_venv / "python"), "-m", "sglang.launch_server", "--model-path"]
    assert cmd[4] == "/models/Qwen"
    assert sys.executable not in cmd


def test_default_command_uses_the_cli_subcommand(fake_venv):
    cmd = build_serve_command("/opt/sglang/bin/sglang", "/models/Qwen")
    assert cmd[:4] == ["/opt/sglang/bin/sglang", "serve", "--model-path", "/models/Qwen"]


def test_arguments_are_appended(fake_venv, monkeypatch):
    from sgl_cli.config.schemas import get_schema_manager

    def fake_build(arguments):
        return ["--tp-size", str(arguments["--tp-size"])]

    monkeypatch.setattr(get_schema_manager(), "build_cli_args", fake_build, raising=False)
    cmd = build_serve_command(
        str(fake_venv / "sglang"), "/m", {"--tp-size": 2}, use_launch_module=True
    )
    assert cmd[-2:] == ["--tp-size", "2"]
