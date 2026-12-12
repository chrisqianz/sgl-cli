#!/usr/bin/env python3
"""补齐日志动作屏（Log Options）新引入的 i18n 键。

与 ``add_menu_keys.py`` / ``add_monitor_keys.py`` 同一套做法：只补缺失的键、不动已有值。

这次补的是 ``logs.opt_*`` 五项 + ``logs.editor_failed``，对位 vllm-cli
``ui/log_viewer.py`` 里 ``options`` 那五条（Display Full Log / Show Last 50 Lines /
Show Last 100 Lines / Open in External Editor / Show Log Path）以及它打开编辑器
失败时的提示。以前菜单里日志是写死 200 行一把梭，所以这五个名字从来没进过语言包。

用完可以留着当模板：下次新增界面文案照抄这个形状，别手改 JSON。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

LOCALES = Path(__file__).resolve().parent.parent / "src" / "sgl_cli" / "i18n" / "locales"

NEW_KEYS: dict[str, dict[str, str]] = {
    "zh": {
        "logs.opt_full": "显示完整日志",
        "logs.opt_last_50": "最近 50 行",
        "logs.opt_last_100": "最近 100 行",
        "logs.opt_editor": "用外部编辑器打开",
        "logs.opt_path": "显示日志文件路径",
        "logs.editor_failed": "打开编辑器 {editor} 失败：{error}",
    },
    "en": {
        "logs.opt_full": "Display full log",
        "logs.opt_last_50": "Show last 50 lines",
        "logs.opt_last_100": "Show last 100 lines",
        "logs.opt_editor": "Open in external editor",
        "logs.opt_path": "Show log file path",
        "logs.editor_failed": "Failed to open editor {editor}: {error}",
    },
}


def main() -> int:
    for code, entries in NEW_KEYS.items():
        path = LOCALES / f"{code}.json"
        if not path.exists():
            print(f"缺少语言包：{path}", file=sys.stderr)
            return 1
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            # 语言包坏了就停下来让人去修，不要在半残的数据上继续写盘
            print(f"读不了语言包 {path}：{exc}", file=sys.stderr)
            return 1
        added = 0
        for dotted, value in entries.items():
            section, _, key = dotted.partition(".")
            bucket = data.setdefault(section, {})
            if key in bucket:
                # 值不一样时不动它也不报错：已有人在译文里做过取舍，覆盖了反而是倒退
                continue
            bucket[key] = value
            added += 1
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"{code}.json 新增 {added} 个键")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
