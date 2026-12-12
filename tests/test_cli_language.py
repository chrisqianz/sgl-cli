"""语言设置必须真的决定界面语言。

回归背景：``sgl lang zh`` 写的是 ``ui.language``，但 ``_apply_globals()`` 读的是
顶层 ``get("language")`` —— 键径不一致，存进去的语言永远读不回来，界面只能跟着
本机 locale 跑（用户在 zh 配置下看到的还是英文）。
"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pytest

from sgl_cli.cli import _apply_globals
from sgl_cli.config import manager as config_manager
from sgl_cli.i18n import t
from sgl_cli.i18n.manager import get_i18n


@pytest.fixture
def isolate(monkeypatch, tmp_path):
    """``_apply_globals`` 动的是进程级单例和日志，测完必须还原。"""
    saved_i18n = get_i18n()
    saved_config = config_manager._config
    for var in ("SGL_CLI_LANG", "LC_ALL", "LC_MESSAGES"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LANG", "en_US.UTF-8")  # 英文 locale，zh 只能来自配置
    yield tmp_path
    config_manager._config = saved_config
    from sgl_cli.i18n.manager import set_i18n

    set_i18n(saved_i18n)


def _config_dir(root: Path, language: str | None) -> Path:
    cfg_dir = root / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    if language is None:
        (cfg_dir / "config.yaml").write_text("version: 1\n", encoding="utf-8")
    else:
        (cfg_dir / "config.yaml").write_text(
            f"version: 1\nui:\n  language: {language}\n", encoding="utf-8"
        )
    return cfg_dir


class TestConfiguredLanguage:
    def test_config_language_is_applied(self, isolate):
        cfg_dir = _config_dir(isolate, "zh")
        _apply_globals(Namespace(config_dir=str(cfg_dir), lang=None, json=False))
        assert get_i18n().language == "zh"
        assert t("menu.title") == "主菜单"
        assert t("common.press_enter") == "按回车继续"

    def test_cli_lang_beats_config(self, isolate):
        cfg_dir = _config_dir(isolate, "zh")
        _apply_globals(Namespace(config_dir=str(cfg_dir), lang="en", json=False))
        assert get_i18n().language == "en"
        assert t("menu.title") == "Main menu"

    def test_auto_follows_env(self, isolate, monkeypatch):
        cfg_dir = _config_dir(isolate, "auto")
        monkeypatch.setenv("SGL_CLI_LANG", "zh_CN.UTF-8")
        _apply_globals(Namespace(config_dir=str(cfg_dir), lang=None, json=False))
        assert get_i18n().language == "zh"

    def test_no_hint_anywhere_is_english(self, isolate):
        cfg_dir = _config_dir(isolate, None)
        _apply_globals(Namespace(config_dir=str(cfg_dir), lang=None, json=False))
        assert get_i18n().language == "en"

    def test_unsupported_language_does_not_crash(self, isolate):
        """配置里写了花哨的值（``fr``）要回退，而不是启动就炸。"""
        cfg_dir = _config_dir(isolate, "fr")
        _apply_globals(Namespace(config_dir=str(cfg_dir), lang=None, json=False))
        assert get_i18n().language in ("en", "zh")
        assert t("menu.title")  # 无论如何都有文案


class TestLanguageAffectsRenderedStrings:
    """菜单/提示语在调用时才查表 —— 别让语言在导入期被钉死。"""

    def test_prompt_text_uses_current_language(self, isolate, use_language):
        from sgl_cli.ui import common

        _config_dir(isolate, "zh")
        use_language("zh")
        assert t("common.press_enter") == "按回车继续"
        assert common.t("common.press_enter") == "按回车继续"
