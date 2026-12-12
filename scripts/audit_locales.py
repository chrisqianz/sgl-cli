"""扫描源码里用到的 ``t("a.b")`` 键，对照 en/zh 词典报缺失。

两类键都要覆盖，历史上漏掉第二类导致界面直接露出 ``pane.key.filter``：

1. 静态字面量：``t('a.b')`` / ``t("a.b")``（单双引号都要匹配）。
2. 运行时拼出来的：注册表里 ``PaneSpec.title_key`` 与 ``PaneAction.label_key``
   （形如 ``f"pane.key.{name}"``），只能把注册表加载起来枚举。

有缺失时以非零码退出，可直接挂进 CI。
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path("src/sgl_cli")
LOCALES = pathlib.Path("src/sgl_cli/i18n/locales")

# t('a.b') / t("a.b")，允许前面是 f-string 或任意表达式字符
STATIC_PATTERN = re.compile(r"""(?<![\w.])t\(\s*['"]([a-z0-9_]+(?:\.[a-zA-Z0-9_]+)+)['"]""")
# 动态键族：f"pane.key.{name}" 这类前缀 + 运行时取值
DYNAMIC_PATTERN = re.compile(r"""['"](pane\.key\.)\{(\w+)\}['"]""")


def load(lang: str) -> dict:
    with open(LOCALES / f"{lang}.json", encoding="utf-8") as fh:
        return json.load(fh)


def lookup(data: dict, key: str) -> str | None:
    cur: object = data
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur if isinstance(cur, str) else None


def static_keys() -> dict[str, list[str]]:
    used: dict[str, list[str]] = {}
    for path in sorted(ROOT.rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for key in STATIC_PATTERN.findall(line):
                used.setdefault(key, []).append(f"{path}:{lineno}")
    return used


def dynamic_keys() -> dict[str, list[str]]:
    """从注册表枚举标题与按键文案；再按前缀族补齐代码里出现过的名字。"""
    used: dict[str, list[str]] = {}
    try:
        sys.path.insert(0, "src")
        from sgl_cli.ui.dashboard.registry import get_registry
    except Exception as exc:
        # 词典审计不该因为导入失败而静默通过
        print(f"!! 无法加载注册表：{exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    for spec in get_registry().all():
        used.setdefault(spec.title_key, []).append(f"registry:{spec.id}")
        for action in spec.actions():
            if action.label_key:
                used.setdefault(action.label_key, []).append(f"registry:{spec.id}#{action.key}")
            if action.description_key:
                used.setdefault(action.description_key, []).append(
                    f"registry:{spec.id}#{action.key}"
                )

    # f"pane.key.{name}" 里 name 可能来自非注册表路径：把源码里出现过的 name 也扫出来
    for path in sorted(ROOT.rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for prefix, _var in DYNAMIC_PATTERN.findall(line):
                used.setdefault(f"{prefix}PLACEHOLDER", []).append(f"{path}:{lineno}")
    used.pop("pane.key.PLACEHOLDER", None)
    return used


def placeholders(text: str | None) -> set[str]:
    return set(re.findall(r"\{(\w+)\}", text or ""))


def main() -> int:
    en, zh = load("en"), load("zh")
    used = static_keys()
    dyn = dynamic_keys()
    for key, where in dyn.items():
        used.setdefault(key, []).extend(where)

    missing_en = {k: v for k, v in used.items() if lookup(en, k) is None}
    missing_zh = {k: v for k, v in used.items() if lookup(zh, k) is None}

    print(
        f"used={len(used)} (static={len(static_keys())}, dynamic={len(dyn)})  "
        f"missing_en={len(missing_en)}  missing_zh={len(missing_zh)}"
    )
    for label, missing in (("en", missing_en), ("zh", missing_zh)):
        print(f"--- missing in {label} ---")
        for key, where in sorted(missing.items()):
            print(f"{key}   <- {', '.join(where[:3])}")

    mismatches: list[str] = []
    for key in sorted(set(used) - set(missing_en) - set(missing_zh)):
        if placeholders(lookup(en, key)) != placeholders(lookup(zh, key)):
            mismatches.append(key)
    print("--- placeholder mismatch ---")
    for key in mismatches:
        print(f"{key}   en={lookup(en, key)!r}  zh={lookup(zh, key)!r}")

    return 1 if (missing_en or missing_zh or mismatches) else 0


if __name__ == "__main__":
    raise SystemExit(main())
