"""占位符门禁（``scripts/audit_placeholders.py``）与 ``t()`` 兜底行为的回归。

为什么值得测：``I18nManager.get`` 在 ``format`` 失败时**原样返回模板**（有意为之，
显示层不该把命令弄崩），于是「少传一个参 / 传了个模板里没有的参」不再报错，
只是屏幕上多出 ``{error}`` 这种花括号。没有这两条，写错参数名可以一路绿灯。
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "audit_placeholders.py"

# sdist 可以不带 scripts/（那是开发用的门禁）。从 tar 包跑测试时整模块跳过，
# 而不是让 importlib 抛一个看不懂的 FileNotFoundError。
pytestmark = pytest.mark.skipif(
    not SCRIPT.exists(), reason="scripts/ 未随包分发（开发门禁脚本只在仓库里有）"
)

FIXTURE = '''"""fixture。"""


def ok(state):
    return t("a.ok", name="x", state=state)


def missing():
    return t("a.missing", name="x")


def extra():
    return t("a.extra", name="x", error="boom")


def escaped():
    return t("a.escaped")


def dynamic(key):
    return t(key, name="x")


def passthrough(**kw):
    return t("a.ok", name="x", **kw)
'''

CATALOGS = {
    "en": {
        "a.ok": "{name} {state}",
        "a.missing": "{name} needs {count}",
        "a.extra": "only {name}",
        "a.escaped": "literal {{name}} here",
    }
}


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location("audit_placeholders", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixture_tree(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    src.mkdir(parents=True)
    (src / "sample.py").write_text(FIXTURE, encoding="utf-8")
    return src


# ---------------------------------------------------------------- 门禁本体


def test_real_tree_has_no_placeholder_mismatch() -> None:
    """整棵 src 必须 0 处不一致 —— 有 1 处就说明某个参数名写错了。"""
    assert _load_script().audit() == []


def test_reports_missing_and_extra_but_skips_dynamic(tmp_path: Path, monkeypatch) -> None:
    """少传要报、多传也要报；键是变量或 ``**kw`` 透传的如实跳过，不假装通过。"""
    module = _load_script()
    monkeypatch.setattr(module, "SRC", _fixture_tree(tmp_path))
    monkeypatch.setattr(module, "_catalogs", lambda: CATALOGS)

    problems = module.audit()
    assert len(problems) == 2, problems
    assert any("a.missing" in line and "count" in line for line in problems), problems
    assert any("a.extra" in line and "error" in line for line in problems), problems


def test_escaped_braces_are_not_placeholders(tmp_path: Path, monkeypatch) -> None:
    """``{{name}}`` 是字面花括号，不能当成占位符误报缺参。"""
    module = _load_script()
    monkeypatch.setattr(module, "SRC", _fixture_tree(tmp_path))
    monkeypatch.setattr(module, "_catalogs", lambda: CATALOGS)

    assert not [line for line in module.audit() if "a.escaped" in line]
    assert module._fields("写作 {{literal}} 与 {real}") == {"real"}


# ------------------------------------------------------------ t() 的运行期兜底


def _manager(language: str, catalog: dict[str, str]) -> Any:
    from sgl_cli.i18n.manager import I18nManager

    manager = I18nManager(language)
    manager._catalogs = {language: dict(catalog)}
    return manager


def test_lenient_mode_returns_template_but_says_so_once(caplog: pytest.LogCaptureFixture) -> None:
    from sgl_cli.i18n import manager as manager_module

    manager_module._WARNED.clear()
    manager = _manager("en", {"gate.lenient": "value {name}"})
    with caplog.at_level(logging.WARNING, logger="sgl_cli.i18n.manager"):
        assert manager.get("gate.lenient") == "value {name}"
        assert manager.get("gate.lenient") == "value {name}"
    assert "gate.lenient" in caplog.text
    assert caplog.text.count("gate.lenient") >= 1
    assert len([r for r in caplog.records if "gate.lenient" in r.getMessage()]) == 1


def test_strict_switch_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """``SGL_CLI_STRICT_I18N`` 是给开发和 CI 用的：让这种 bug 当场炸出来。"""
    from sgl_cli.i18n.manager import I18nFormatError

    monkeypatch.setenv("SGL_CLI_STRICT_I18N", "1")
    manager = _manager("en", {"gate.strict": "value {name}"})
    with pytest.raises(I18nFormatError, match="gate.strict"):
        manager.get("gate.strict", nope=1)


def test_template_without_placeholders_never_complains(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """没占位符的模板不该被拖进 format 失败那条路（避免噪声）。"""
    manager = _manager("en", {"gate.plain": "just words"})
    with caplog.at_level(logging.WARNING, logger="sgl_cli.i18n.manager"):
        assert manager.get("gate.plain") == "just words"
    assert not caplog.records
