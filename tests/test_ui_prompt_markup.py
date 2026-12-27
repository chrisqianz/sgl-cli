"""提示语必须由 rich 渲染，不能塞进内置 ``input()``。

回归背景：``ui/common.py`` 里 ``input(f"\\n[dim]{text}[/dim]")`` —— ``input()``
不解析 rich markup，用户在每个等回车的页面上都看到字面量
``[dim]Press Enter to continue[/dim]``（而且因为是内置函数打的，语言也换不过来）。
"""

from __future__ import annotations

import builtins
import io
from typing import Any

import pytest
from rich.console import Console

from sgl_cli.ui import common


@pytest.fixture
def ui(monkeypatch):
    """把模块级 console 换成记到 buffer 的终端态 Console。

    ``force_terminal=True`` 才会真打出 ANSI —— 这样"样式丢了"和"标签泄漏"
    两种回归都能被断言抓到。
    """
    buf = io.StringIO()
    # ``highlight=False`` 跟生产环境的共享 Console 一致，否则 rich 的词法高亮会把
    # 默认值拆成一段段 ANSI，测不出真实输出
    monkeypatch.setattr(
        common, "console", Console(file=buf, force_terminal=True, highlight=False, width=80)
    )
    return buf


def _stub_input(monkeypatch, replies: list[str]) -> list[tuple]:
    """替掉内置 ``input()``，顺便记下它收到的参数。"""
    seen: list[tuple] = []
    pool = list(replies)

    def _fake(*args):
        seen.append(args)
        if pool:
            return pool.pop(0)
        return ""

    monkeypatch.setattr(builtins, "input", _fake)
    return seen


class TestPause:
    def test_prompt_is_rendered_not_leaked(self, ui, monkeypatch, use_language):
        use_language("zh")
        seen = _stub_input(monkeypatch, [""])
        common.pause()
        out = ui.getvalue()
        assert "按回车继续" in out
        assert "[dim]" not in out and "[/dim]" not in out
        assert "\x1b[2m" in out  # 样式确实由 rich 打出来，不是整段丢弃
        assert seen == [()], "提示语不该再交给 input()（它不解析 markup）"

    def test_custom_prompt_stays_plain_safe(self, ui, monkeypatch):
        seen = _stub_input(monkeypatch, [""])
        common.pause("按回车返回菜单")
        out = ui.getvalue()
        assert "按回车返回菜单" in out
        assert "[dim]" not in out
        assert seen == [()]

    def test_markup_in_prompt_is_shown_literally(self, ui, monkeypatch):
        """文案里带方括号（路径、目录名等）时必须原样显示，不能当 markup 解释。"""
        _stub_input(monkeypatch, [""])
        common.pause("看看 [logs] 目录")
        out = ui.getvalue()
        assert "[logs]" in out  # escape 过 —— 既不漏标签也不被吃掉
        assert "[dim]" not in out

    def test_eof_adds_newline(self, ui, monkeypatch):
        def _boom(*args):
            raise EOFError

        monkeypatch.setattr(builtins, "input", _boom)
        common.pause()  # 不该把异常抛给菜单循环
        assert ui.getvalue().endswith("\n")

    def test_ctrl_c_is_swallowed(self, ui, monkeypatch):
        def _boom(*args):
            raise KeyboardInterrupt

        monkeypatch.setattr(builtins, "input", _boom)
        common.pause()


class TestPromptText:
    def test_default_hint_is_styled_not_leaked(self, ui, monkeypatch):
        seen = _stub_input(monkeypatch, ["  /models/Qwen3-8B "])
        value = common.prompt_text("模型路径", default="/models/x")
        out = ui.getvalue()
        assert value == "/models/Qwen3-8B"  # 顺手锁住 strip
        assert "模型路径" in out and "/models/x" in out
        assert "[dim]" not in out and "[/dim]" not in out
        assert "\x1b[2m" in out
        assert seen == [()], "提示语不该由 input() 打"

    def test_password_prompt_is_plain_text(self, ui, monkeypatch):
        got: dict[str, str] = {}

        def _fake_getpass(prompt: str = "") -> str:
            got["prompt"] = prompt
            return "s3cret"

        monkeypatch.setattr(common.getpass, "getpass", _fake_getpass)
        assert common.prompt_text("密钥", default="abc", password=True) == "s3cret"
        assert got["prompt"] == "密钥 (abc) "
        assert "[" not in got["prompt"]  # getpass 写 /dev/tty，上不了样式

    def test_empty_without_default_returns_none(self, ui, monkeypatch):
        _stub_input(monkeypatch, [""])
        assert common.prompt_text("模型路径") is None

    def test_eof_returns_none_and_newline(self, ui, monkeypatch):
        def _boom(*args):
            raise EOFError

        monkeypatch.setattr(builtins, "input", _boom)
        assert common.prompt_text("模型路径", default="x") is None
        assert ui.getvalue().endswith("\n")


class _Ask:
    """替掉 ``inquirer.prompt``：记下它拿到的题目，并「选中」某一项。"""

    def __init__(self, pick: int | str = 0) -> None:
        self.pick = pick
        self.questions: list[Any] = []

    def __call__(self, questions, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        self.questions = list(questions)
        question = self.questions[0]
        chosen = question.choices[self.pick] if isinstance(self.pick, int) else self.pick
        return {question.name: chosen}


class TestInquirerPrompts:
    """选择框的选项文本得由 inquirer 自己画得出来 —— 它不经过 rich。

    回归背景（真机截图）：参数分组屏把 ``[dim]`` 原样打在了屏幕上 ——

        编辑参数 · test  [dim]548 条参数 · sglang 1.0.0 · 来自本机 sglang[/dim]:
          模型  [dim]0/44[/dim]

    ``inquirer`` 用 ``readchar`` + ``print`` 自己渲染列表，rich markup 对它只是
    普通字符。样式该由 rich 打的（``console.print``）归 rich，交给 inquirer 的
    一律得是纯文本。
    """

    def test_markup_stripped_from_message_and_choices(self, monkeypatch, use_language) -> None:
        from sgl_cli.ui import navigation

        use_language("zh")
        ask = _Ask(1)
        monkeypatch.setattr(navigation.inquirer, "prompt", ask)

        labels = ["🔍 搜索全部参数", "模型  [dim]0/44[/dim]", "服务  [dim]0/27[/dim]"]
        picked = navigation.unified_prompt("group", "编辑参数  [dim]548 条参数[/dim]", labels)

        question = ask.questions[0]
        assert "[dim]" not in question.message and "[/dim]" not in question.message
        assert "548 条参数" in question.message  # 内容留下，标签去掉
        for choice in question.choices:
            assert "[dim]" not in choice and "[/dim]" not in choice
        assert "0/44" in question.choices[1]
        assert picked == labels[1], "返回值必须是原标签：上层用 labels.index() 反解下标"

    def test_group_screen_index_lookup_still_resolves(self, monkeypatch, use_language) -> None:
        """分组屏的真实用法：``entries[labels.index(picked)]`` 不能因为去标签而错位。"""
        from sgl_cli.ui import navigation

        use_language("zh")
        monkeypatch.setattr(navigation.inquirer, "prompt", _Ask(3))
        labels = [
            "🔍 搜索全部参数",
            "⌨ 直接敲 name=value（高级）",
            "★ 模型  [dim]1/44[/dim]",
            "  服务  [dim]0/27[/dim]",
            "完成",
        ]
        entries: list[tuple[str, str | None]] = [
            ("search", None),
            ("manual", None),
            ("group", "model"),
            ("group", "serving"),
            ("done", None),
        ]

        picked = navigation.unified_prompt("group", "编辑参数", labels, allow_back=False)
        assert picked is not None
        assert entries[labels.index(picked)] == ("group", "serving")

    def test_back_still_maps_with_markup(self, monkeypatch, use_language) -> None:
        from sgl_cli.ui import navigation

        use_language("zh")
        monkeypatch.setattr(navigation.inquirer, "prompt", _Ask(-1))
        picked = navigation.unified_prompt("pick", "挑一个  [dim]3 项[/dim]", ["甲  [dim]a[/dim]"])
        assert picked == navigation.BACK

    def test_prompt_choice_maps_display_label_back_to_value(
        self, monkeypatch, use_language
    ) -> None:
        from sgl_cli.ui import navigation

        use_language("zh")
        ask = _Ask(0)
        monkeypatch.setattr(navigation.inquirer, "prompt", ask)

        value = navigation.prompt_choice(
            "layout",
            "布局  [dim]四种[/dim]",
            [("ops", "运维  [dim]4 窗[/dim]"), ("perf", "性能  [dim]2 窗[/dim]")],
            allow_back=False,
        )
        assert value == "ops"
        assert ask.questions[0].choices[0] == "运维  4 窗"

    def test_user_data_brackets_are_kept(self, monkeypatch, use_language) -> None:
        """参数值里的方括号不能被当成 markup 吃掉（``--json-args {"a": 1}``）。"""
        from sgl_cli.ui import navigation

        use_language("zh")
        ask = _Ask(0)
        monkeypatch.setattr(navigation.inquirer, "prompt", ask)

        labels = ['extra_args  [dim]{"a": 1}[/dim]', "keep  [dim][foo][/dim]"]
        navigation.unified_prompt("other", "档位里的其它参数", labels, allow_back=False)

        assert ask.questions[0].choices[0] == 'extra_args  {"a": 1}'
        assert ask.questions[0].choices[1] == "keep  [foo]"

    def test_install_hint_brackets_survive(self, monkeypatch, use_language) -> None:
        """``pip install 'sglang[all]'`` 里的 ``[all]`` 是包名的 extra，不是标签。"""
        from sgl_cli.i18n import t
        from sgl_cli.ui import navigation

        use_language("en")
        ask = _Ask(0)
        monkeypatch.setattr(navigation.inquirer, "prompt", ask)

        hint = t("detect.install_hint")  # pip install "sglang[all]" or …
        navigation.unified_prompt("pick", hint, ["ok"], allow_back=False)
        assert "sglang[all]" in ask.questions[0].message

    def test_unparseable_markup_does_not_block_the_prompt(self, monkeypatch, use_language) -> None:
        """rich 解析不了的字符串（没闭合的方括号）不该把选择框整个挡住。"""
        from sgl_cli.ui import navigation

        use_language("zh")
        monkeypatch.setattr(navigation.inquirer, "prompt", _Ask(0))
        picked = navigation.unified_prompt(
            "pick", "坏标签 [dim 没闭合", ["就这样"], allow_back=False
        )
        assert picked == "就这样"  # 没抛异常，项还在


class TestPromptMultiline:
    def test_reads_until_blank_line(self, ui, monkeypatch, use_language) -> None:
        """多行粘贴：空行才收尾，行尾反斜杠的续行全部保留。"""
        use_language("zh")
        _stub_input(
            monkeypatch,
            ["sglang serve \\", "  --model-path /m \\", "  --tp 1", ""],
        )
        assert common.prompt_multiline("粘贴命令") == (
            "sglang serve \\\n  --model-path /m \\\n  --tp 1"
        )

    def test_eof_returns_partial_input(self, ui, monkeypatch, use_language) -> None:
        """管道里读到 EOF：已读到的行照样交出去，别把整段粘贴丢掉。"""
        use_language("zh")

        def _eof(*_args):
            raise EOFError

        monkeypatch.setattr(builtins, "input", _eof)
        # 第一次 input 抛 EOF → 没有任何行
        assert common.prompt_multiline("粘贴命令") is None

    def test_blank_first_line_is_cancel(self, ui, monkeypatch, use_language) -> None:
        use_language("zh")
        _stub_input(monkeypatch, [""])
        assert common.prompt_multiline("粘贴命令") is None
