"""Theme regression tests for the inquirer-based menus.

``inquirer`` 3.x turned ``theme.Question`` / ``theme.List`` into namedtuples and
renamed ``brackets_token`` to ``brackets_color``. Assigning a field that no
longer exists used to crash the very first menu render with::

    AttributeError: type object 'question' has no attribute 'brackets_token'

which made ``sgl`` (no subcommand -> interactive menu) unusable. These tests
pin the three things that check needs: the fields exist, the values are real
ANSI strings, and a theme missing a field is skipped instead of raising.
"""

from __future__ import annotations

import pytest
from blessed import Terminal

from sgl_cli.ui import navigation
from sgl_cli.ui.navigation import BACK, _theme, prompt_choice, unified_prompt

# (section, field) -> blessed attribute we expect to be assigned.
WANTED = {
    ("List", "selection_color"): "bright_cyan",
    ("Question", "mark_color"): "bright_cyan",
    ("Question", "brackets_color"): "bright_cyan",
}


@pytest.fixture()
def styled():
    # 非 tty 下 blessed 会给空串，必须强制开样式才测得到真实颜色。
    return Terminal(force_styling=True)


def test_every_assigned_field_exists_on_the_installed_theme(styled):
    theme = _theme(styled)
    for section, field in WANTED:
        obj = getattr(theme, section)
        assert field in obj._fields, f"theme.{section} lost {field} in this inquirer version"


class _AlwaysStyled:
    """假终端：能力表写死。

    ``Terminal(force_styling=True)`` 只保证 blessed「愿意」输出样式，不保证
    terminfo 里真有 ``bright_cyan`` —— 无 tty 的沙箱/CI 里它退成
    ``NullCallableString``，于是 ``value == getattr(styled, attr)`` 成了「空串 == 空串」
    的空测试。把能力写死，下面的断言才是断言。
    """

    does_styling = True
    normal = "\x1b[0m"
    bright_cyan = "\x1b[96m"


def test_theme_values_are_ansi_not_bare_colour_names():
    """inquirer interpolates these directly, so a colour *name* would print literally."""
    styled = _AlwaysStyled()
    theme = _theme(styled)
    for (section, field), attr in WANTED.items():
        value = getattr(getattr(theme, section), field)
        assert value == getattr(styled, attr)
        assert value.startswith("\x1b"), (
            f"theme.{section}.{field} == {value!r} is not an ANSI string"
        )


def test_theme_gives_plain_strings_when_terminal_has_no_capability():
    """终端没能力时宁可不上色，也不能把 ``"bright_cyan"`` 这个字面量打上屏。"""

    class _Bare:
        does_styling = False
        normal = ""
        bright_cyan = ""

    theme = _theme(_Bare())
    for section, field in WANTED:
        value = getattr(getattr(theme, section), field)
        assert value == "", f"theme.{section}.{field} == {value!r} 会被原样打出来"


def test_theme_skips_fields_the_installed_version_does_not_have(styled, monkeypatch):
    """The reported crash: a theme without ``brackets_color`` must be skipped, not raise."""
    import collections

    import inquirer.themes as themes

    class Stripped:
        def __init__(self):
            self.Question = collections.namedtuple("question", "mark_color")
            self.List = collections.namedtuple("List", "selection_color")

    monkeypatch.setattr(themes, "Default", Stripped)
    theme = navigation._theme(styled)  # no AttributeError
    assert theme.Question.mark_color == styled.bright_cyan  # type: ignore[attr-defined]  # namedtuple 字段运行时才存在
    assert not hasattr(theme.Question, "brackets_color")


def test_theme_survives_a_theme_without_the_sections_at_all(styled, monkeypatch):
    import inquirer.themes as themes

    class Bare:
        pass

    monkeypatch.setattr(themes, "Default", Bare)
    navigation._theme(styled)  # must not raise


class CapturedPrompt:
    """Stand in for ``inquirer.prompt``; records the theme it was handed."""

    def __init__(self, answer):
        self.answer = answer
        self.themes: list = []
        self.questions: list = []

    def __call__(self, questions, theme=None):
        self.questions.append(questions)
        self.themes.append(theme)
        return {questions[0].name: self.answer}


def test_prompt_choice_hands_inquirer_a_usable_theme(monkeypatch, styled):
    captured = CapturedPrompt("Start server")
    monkeypatch.setattr(navigation.inquirer, "prompt", captured)
    monkeypatch.setattr(navigation, "_theme", lambda term=None: _theme(styled))

    value = prompt_choice("action", "Pick", [("serve", "Start server"), ("stop", "Stop")])

    assert value == "serve"
    theme = captured.themes[0]
    assert theme.Question.brackets_color == styled.bright_cyan  # type: ignore[attr-defined]  # namedtuple 字段运行时才存在
    assert theme.List.selection_color == styled.bright_cyan  # type: ignore[attr-defined]


def test_prompt_choice_maps_back_and_cancel(monkeypatch):
    from sgl_cli.i18n import t

    monkeypatch.setattr(navigation.inquirer, "prompt", CapturedPrompt(t("common.back")))
    assert prompt_choice("a", "m", [("x", "X")]) == BACK

    monkeypatch.setattr(navigation.inquirer, "prompt", lambda questions, theme=None: None)
    assert prompt_choice("a", "m", [("x", "X")]) is None
    assert unified_prompt("a", "m", ["X"]) is None


def test_prompt_choice_rejects_empty_choices(monkeypatch):
    """``prompt_choice`` 空选项直接返回；``unified_prompt`` 不同，它会补上「返回」再问。"""
    monkeypatch.setattr(
        navigation.inquirer, "prompt", lambda *a, **k: pytest.fail("must not prompt")
    )
    assert prompt_choice("a", "m", []) is None

    captured = CapturedPrompt("BACK-ish")
    monkeypatch.setattr(navigation.inquirer, "prompt", captured)
    unified_prompt("a", "m", [])
    assert len(captured.questions[0][0].choices) == 1  # 只剩「返回」
