#!/usr/bin/env python3
"""扫源码里**漏网的硬编码中文** —— i18n 覆盖审计的另外半边。

``scripts/audit_locales.py`` 只能回答"用到的 key 在两份语言包里都有吗"，
回答不了"有没有哪句中文根本没走 ``t()``"。后者才是"i18n 还没做完"的真实形态：
英文用户看到半句中文，而且这类字符串不会让任何测试变红。

做法：``ast`` 遍历 ``src/`` 下每个字符串字面量，含 CJK 就报，排除三类合法情况：

* 文档字符串（模块/类/函数 docstring）—— 中文注释与说明是项目风格，不是 UI 文案；
* ``t("...")`` / ``t(f"...")`` 的第一个参数 —— 那是 key，不是文案；
* ``i18n/`` 目录自身与 ``__main__`` 里给 ``argparse`` 的 help —— 见下方豁免表。

退出码非 0 = 还有漏网的，CI/自查都能用。
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "sgl_cli"
CJK = range(0x4E00, 0x9FFF)

#: 允许出现中文字面量的相对路径前缀。
#: ``i18n/`` 是语言包本身；``dashboard/panes/`` 里的中文是**渲染注释与占位说明**？
#: 不 —— 窗口文案必须双语，所以这里不放行；只放行纯离线模块。
EXEMPT_DIRS = ("i18n/",)


def _is_cjk(text: str) -> bool:
    return any(ord(ch) in CJK for ch in text)


def _docstrings(tree: ast.Module) -> set[int]:
    """收集所有 docstring 的行号，它们不算 UI 文案。"""
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None)
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                value = body[0].value
                if isinstance(value.value, str):
                    lines.update(range(value.lineno, (value.end_lineno or value.lineno) + 1))
    return lines


def _t_key_args(tree: ast.Module) -> set[int]:
    """``t("key")`` 的第一个实参是键名，允许含中文（虽然正常不该有）。"""
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = getattr(func, "id", None) or getattr(func, "attr", None)
            if name == "t" and node.args:
                first = node.args[0]
                lines.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    return lines


def _log_args(tree: ast.Module) -> set[int]:
    """``logger.debug/info/warning/error/exception(...)`` 的文案豁免。

    日志是给维护者看的，不是给用户看的：本项目约定注释与日志用中文，
    把它们强推上 i18n 只会得到一堆没人读的英文日志。审计要卡的是 UI 文案。
    """
    lines: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        value = getattr(func, "value", None)
        name = getattr(func, "attr", None)
        holder = getattr(value, "id", None) or getattr(value, "attr", None)
        if name in {"debug", "info", "warning", "warn", "error", "exception", "critical"} and str(
            holder
        ).lower() in {
            "logger",
            "log",
            "_log",
        }:
            for arg in node.args:
                lines.update(range(arg.lineno, (arg.end_lineno or arg.lineno) + 1))
    return lines


def _i18n_ignored(tree: ast.Module, physical: list[str]) -> set[int]:
    """标了 ``# i18n-ignore`` 的**整条语句**覆盖到的行号。

    按语句取行区间而不是只看常量那一行：格式化器（black / ruff format）会把一条
    语句拆成好几行，字据留在末行，只查单行的话一格式化豁免就失效 —— 这坑真踩过：
    ``config/sync.py`` 的 ``"开关"`` 被拆到上一行、``ui/navigation.py`` 的 ``"一"``
    同理，门禁当场报 2 处假阳性。
    """
    lines: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt):
            continue
        start = node.lineno
        end = getattr(node, "end_lineno", None) or start
        if any("# i18n-ignore" in physical[i - 1] for i in range(start, end + 1)):
            lines.update(range(start, end + 1))
    return lines


def main() -> int:
    findings: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        rel = str(path.relative_to(SRC.parent.parent))
        if any(rel.startswith(f"src/sgl_cli/{d}") for d in EXEMPT_DIRS):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        physical = path.read_text(encoding="utf-8").splitlines()
        skip = (
            _docstrings(tree) | _t_key_args(tree) | _log_args(tree) | _i18n_ignored(tree, physical)
        )
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                continue
            if node.lineno in skip or not _is_cjk(node.value):
                continue
            findings.append(f"{rel}:{node.lineno}: {node.value[:70]!r}")

    for line in findings:
        print(line)
    print(f"硬编码中文：{len(findings)} 处")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
