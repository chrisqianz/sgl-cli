#!/usr/bin/env python3
"""补齐"复刻 vllm-cli 主页面 + 主菜单"新引入的 i18n 键。

与 ``add_monitor_keys.py`` 同一套做法：只补缺失的键、不动已有值、保持键序稳定。

新增的都是这次才用到的东西：

* ``app.subtitle`` —— 主页面字标下面那行副标题，对齐 vllm-cli 的
  ``ui/welcome.py``（字标 + subtitle + 版本 + tagline）。
* ``menu.*`` —— 任务式主菜单要问的话（模型路径、端口、自定义参数、各类确认）。
* ``settings.reset*`` —— 设置屏末尾的"恢复默认配置"，对齐 vllm-cli Settings。
* ``common.confirm_*_suffix`` —— 把 ``ui/common.py`` 里最后三处硬编码中文
  （``按 Enter 继续…`` / ``（y/N）`` / ``（输入 yes 确认）``）挪进语言包。

用完可以留着当模板：下次新增界面文案照抄这个形状，别手改 JSON。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

LOCALES = Path(__file__).resolve().parent.parent / "src" / "sgl_cli" / "i18n" / "locales"

NEW_KEYS: dict[str, dict[str, str]] = {
    "zh": {
        "app.subtitle": "SGLang 本地开发控制台 · 多窗口实时监控",
        "menu.goodbye": "已退出 sgl-cli，祝推理顺利。",
        "menu.model_prompt": "模型路径或 HuggingFace ID",
        "menu.pick_server": "选择服务",
        "menu.confirm_launch": "按上面的命令启动？",
        "menu.custom_hint": "逐行输入 sglang 参数（name=value，如 mem_fraction_static=0.85），空行结束。",
        "menu.custom_prompt": "参数 {count}（name=value，空行结束）",
        "menu.custom_invalid": "格式应为 name=value，已忽略：{value}",
        "settings.reset": "恢复默认配置",
        "settings.reset_confirm": "确定要清空 {path} 里的全部自定义配置？",
        "common.confirm_yn_suffix": "（y/N）",
        "common.confirm_yes_suffix": "（输入 yes 确认）",
    },
    "en": {
        "app.subtitle": "SGLang local dev console · multi-pane live monitoring",
        "menu.goodbye": "Left sgl-cli. Happy inference.",
        "menu.model_prompt": "Model path or HuggingFace ID",
        "menu.pick_server": "Pick a server",
        "menu.confirm_launch": "Launch with that command?",
        "menu.custom_hint": "Enter sglang flags one per line (name=value, e.g. mem_fraction_static=0.85); blank line to finish.",
        "menu.custom_prompt": "Flag {count} (name=value, blank to finish)",
        "menu.custom_invalid": "Expected name=value, ignored: {value}",
        "settings.reset": "Restore default config",
        "settings.reset_confirm": "Wipe every custom setting in {path}?",
        "common.confirm_yn_suffix": " (y/N)",
        "common.confirm_yes_suffix": " (type yes to confirm)",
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
            # 语言包读不了 / 不是合法 JSON（手写改环了）——说清楚是哪个文件，
            # 不然是堆一个 traceback 到用户脸上
            print(f"读取语言包失败 {path}：{exc}", file=sys.stderr)
            return 1
        added = 0
        for dotted, value in entries.items():
            section, _, key = dotted.partition(".")
            bucket = data.setdefault(section, {})
            if key in bucket and bucket[key] != value:
                # 值不一样时不动它也不报错：已有人在译文里做过取舍，覆盖了反而是倒退
                continue
            if key not in bucket:
                bucket[key] = value
                added += 1
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"{code}.json 新增 {added} 个键")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
