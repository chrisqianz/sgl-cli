"""``config.yaml`` 只写用户真写过的键。

回归背景：``save()`` 直接落 ``load()`` 的结果，而 ``load()`` 是合并过默认值的
一份内存快照。于是任何一次 ``sgl config set`` / 菜单改设置，都会把
``sglang.binary: sglang`` 这类默认值一起写进盘 —— 从此
``authored("sglang.binary")`` 永远非空，「没配过 → 自动发现」这条链就被焊死了，
升级默认值也再也传不下去。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sgl_cli.config.manager import ConfigManager


def _config(tmp_path: Path) -> ConfigManager:
    return ConfigManager(config_dir=tmp_path / "cfg")


def test_save_writes_only_what_the_user_set(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    assert cfg.get("server.defaults.port") == 30000  # 默认值读得到

    cfg.set("ui.language", "zh")
    text = (tmp_path / "cfg" / "config.yaml").read_text(encoding="utf-8")

    assert "language" in text
    assert "30000" not in text  # 没配过的端口不该落盘
    assert "binary" not in text


def test_auto_discovery_survives_an_unrelated_setting(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cfg.set("ui.dashboard.layout", "ops")
    assert cfg.authored("sglang.binary") is None

    # 换进程重读一遍：默认值不该被上一次 save 写死
    again = _config(tmp_path)
    assert again.authored("sglang.binary") is None
    assert again.get("sglang.binary") == "sglang"


def test_an_explicit_setting_is_still_persisted(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cfg.set("sglang.binary", "/opt/venv/bin/sglang")

    again = _config(tmp_path)
    assert again.authored("sglang.binary") == "/opt/venv/bin/sglang"
    assert again.get("sglang.binary") == "/opt/venv/bin/sglang"


def test_explicit_binary_beats_auto_discovery_on_a_fresh_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """回归：``authored()`` 没先 load 就查表，新实例上永远读到「没配过」。"""
    monkeypatch.setattr("sgl_cli.system.discovery.find_sglang", lambda: "/auto/bin/sglang")
    _config(tmp_path).set("sglang.binary", "/opt/venv/bin/sglang")

    again = _config(tmp_path)  # 全新实例，一次 get 都没调过
    assert again.sglang_binary_is_auto() is False
    assert again.get_sglang_binary() == "/opt/venv/bin/sglang"


def test_without_a_configured_binary_discovery_kicks_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sgl_cli.system.discovery.find_sglang", lambda: "/auto/bin/sglang")
    cfg = _config(tmp_path)
    assert cfg.sglang_binary_is_auto() is True
    assert cfg.get_sglang_binary() == "/auto/bin/sglang"


def test_save_is_atomic_and_keeps_key_order(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cfg.set("server.defaults.port", 8100)
    cfg.set("ui.language", "en")

    text = (tmp_path / "cfg" / "config.yaml").read_text(encoding="utf-8")
    assert text.index("server") < text.index("ui")  # sort_keys=False
    assert not list((tmp_path / "cfg").glob("*.tmp"))
