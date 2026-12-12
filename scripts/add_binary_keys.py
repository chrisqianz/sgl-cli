#!/usr/bin/env python3
"""一次性补丁：补 sglang 可执行文件「自动发现」标注与 doctor 提示所需文案。

形状与 add_menu_keys.py / add_error_keys.py 一致，只为幂等与可复跑：
重复执行只补缺失的键，已存在的值原样保留。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

LOCALES = Path(__file__).resolve().parent.parent / "src" / "sgl_cli" / "i18n" / "locales"

KEYS: dict[str, dict[str, str]] = {
    "settings.value_auto": {"zh": "自动发现", "en": "auto-detected"},
    "settings.value_manual": {"zh": "已手动设置", "en": "set manually"},
    "doctor.sglang_auto": {"zh": "自动发现", "en": "auto-detected"},
    "doctor.sglang_manual": {"zh": "按配置", "en": "configured"},
}


def main() -> int:
    for lang in ("zh", "en"):
        path = LOCALES / f"{lang}.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            # 静默 except 会把"没写进去"演成"写好了"（json.JSONDecodeError 不是 OSError）
            print(f"!! {path.name} 读不了：{exc}", file=sys.stderr)
            return 1
        added = 0
        for dotted, values in KEYS.items():
            section, _, leaf = dotted.rpartition(".")
            node = data.setdefault(section, {})
            if leaf not in node:
                node[leaf] = values[lang]
                added += 1
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"{path.name}: +{added} 键（共 {len(data)} 段）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
