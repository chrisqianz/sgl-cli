"""Error hints must name commands the user can actually run.

``SglangNotFoundError`` used to print::

    run `sgl-cli doctor`, or `sgl-cli config set sglang.binary /path/to/sglang`

but there is no ``doctor`` subcommand — the real one is ``sgl system doctor`` — so
the advice dead-ended exactly when the user needed it. This walks every literal
``hint=`` in ``src`` and checks the ``sgl …`` commands it names exist.
"""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "sgl_cli"

# 提示里 ``sgl-cli to manage it`` 这类散文不是命令，跳过。
STOP_WORDS = {
    "to",
    "is",
    "are",
    "if",
    "and",
    "or",
    "the",
    "a",
    "an",
    "before",
    "after",
    "then",
    "not",
    "no",
    "first",
    "just",
    "use",
    "run",
}

COMMAND_RE = re.compile(r"\bsgl(?:-cli)?\s+([a-z][a-z-]*)(?:\s+([a-z][a-z-]+))?")


def _subcommands(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    """取一个 parser 的子命令表（argparse 内部结构，够用就行）。"""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices or {})
    return {}


@pytest.fixture(scope="module")
def command_tree():
    from sgl_cli.cli.parser import build_parser

    return _subcommands(build_parser())


def _hints() -> list[tuple[Path, int, str]]:
    found: list[tuple[Path, int, str]] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "hint":
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    found.append((path, node.value.lineno or node.lineno, node.value.value))
    return found


def test_there_are_hints_to_check():
    assert _hints(), "no literal hint= found — did the error layer move?"


@pytest.mark.parametrize("path,line,hint", _hints(), ids=lambda v: str(v)[:60])
def test_hint_commands_exist(path, line, hint, command_tree):  # noqa: ARG001 - id 里带位置
    for top, sub in COMMAND_RE.findall(hint):
        if top in STOP_WORDS:
            continue
        assert top in command_tree, (
            f"{path.relative_to(SRC)}:{line} hint names unknown command `sgl {top}`: {hint!r}"
        )
        if sub and sub not in STOP_WORDS:
            children = _subcommands(command_tree[top])
            if children:
                assert sub in children, (
                    f"{path.relative_to(SRC)}:{line} hint names unknown subcommand "
                    f"`sgl {top} {sub}` (have: {sorted(children)}): {hint!r}"
                )
