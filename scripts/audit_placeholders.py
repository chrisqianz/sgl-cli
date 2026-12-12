#!/usr/bin/env python3
"""占位符门禁：每条 ``t("key", ...)`` 传的参必须填得进文案里的 ``{...}``。

为什么要有它 —— :meth:`sgl_cli.i18n.manager.I18nManager.get` 在 ``format``
抛 ``KeyError`` 时**原样返回模板**（这是有意的兜底：缺参不该让程序崩），
代价是写错参数名不再报错，只是屏幕上多出 ``{error}`` 这种花括号。
本工具补上缺的那一腿：静态比对调用点实参 ∩ 模板占位符，两侧都查。

用法::

    python scripts/audit_placeholders.py            # 报告
    python scripts/audit_placeholders.py --strict   # 有问题就 exit 1

两侧都查是有原因的：少传 = 屏幕上留花括号；多传 = 你以为某个信息给了用户，
其实它根本没出现在任何一版文案里（``t("x", error=...)`` 而 ``x`` 没有
``{error}`` 就是这么躲过全部测试的）。

查不到的情形如实跳过，不假装通过：键是变量/拼接的、``**kwargs`` 透传的调用
都只能静态跳过，它们由各自的行为测试负责。
"""

from __future__ import annotations

import ast
import json
import re
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "sgl_cli"
LOCALES = SRC / "i18n" / "locales"


def _fields(template: str) -> set[str]:
    """模板里的具名占位符（``{name}``、``{a.b}`` 取 ``a``；``{0}``/``{{literal}}`` 忽略）。

    只信 ``string.Formatter``：它就是 ``str.format`` 的语义。正则会把 ``{{name}}``
    这种转义字面花括号当成占位符 —— 误报比漏报更让人不想跑门禁。
    """
    found: set[str] = set()
    for _, field, _, _ in string.Formatter().parse(template):
        if not field:
            continue
        head = re.split(r"[.\[]", field, maxsplit=1)[0]
        if head and not head.isdigit():
            found.add(head)
    return found


def _catalogs() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for path in sorted(LOCALES.glob("*.json")):
        out[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return out


def _literal_key(node: ast.expr) -> str | None:
    """能静态确定的键；``f"…"`` / 变量 / 拼接一律返回 None（跳过，不猜）。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _call_kwargs(node: ast.Call) -> set[str] | None:
    """调用点的具名实参；出现 ``**x`` 就返回 None（无法静态确定）。"""
    names: set[str] = set()
    for kw in node.keywords:
        if kw.arg is None:
            return None
        names.add(kw.arg)
    return names


def _rel(path: Path) -> str:
    """报告里的路径：树在仓库外（测试用临时目录）时退回绝对路径，不炸。"""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:  # pragma: no cover - 只有 fixture 树会走到
        return str(path)


def audit() -> list[str]:
    catalogs = _catalogs()
    if not catalogs:
        return [f"no locale files under {LOCALES}"]
    problems: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                continue
            if node.func.id not in {"t", "t_plural"} or not node.args:
                continue
            key = _literal_key(node.args[0])
            if key is None:
                continue
            kwargs = _call_kwargs(node)
            if kwargs is None:
                continue
            langs = {lang: catalog[key] for lang, catalog in catalogs.items() if key in catalog}
            if not langs:
                continue  # 缺键由 audit_locales.py 负责，这里不重复报
            want: set[str] = set()
            for text in langs.values():
                want |= _fields(text)
            missing = want - kwargs
            extra = kwargs - want - {"key", "count", "n"}
            rel = _rel(path)
            if missing:
                problems.append(
                    f"{rel}:{node.lineno}: t({key!r}) 缺参数 {sorted(missing)}"
                    f" —— 屏幕上会留下花括号"
                )
            if extra:
                problems.append(
                    f"{rel}:{node.lineno}: t({key!r}) 多传了 {sorted(extra)}"
                    f" —— 文案里没有这些占位符，用户看不到它们"
                )
    return problems


def main() -> int:
    strict = "--strict" in sys.argv
    problems = audit()
    for line in problems:
        print(line)
    verdict = "OK" if not problems else f"{len(problems)} 处不一致"
    print(f"t() 调用点静态校验：{verdict}")
    return 1 if problems and strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
