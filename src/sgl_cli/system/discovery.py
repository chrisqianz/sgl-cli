"""自己找 sglang 可执行文件。

用户要的是「在 sgl-cli 的 venv 里 ``pip install sglang`` 就该自动捕获」，而不是
先去 Settings 里手填路径。所以 ``sglang.binary`` 只是**覆盖项**：没配置时按
「当前解释器同目录（venv 的 ``bin``）→ PATH」找一遍，找到就用绝对路径，
这样 ``doctor`` 与菜单里显示的就是真正被执行的那个文件。

本模块**不 import 包内任何东西**，供 ``config/manager.py`` 在函数内懒加载，
避免 ``config ⇄ system`` 形成导入环。
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

# Windows 上 console script 是 sglang.exe（.bat 不可执行，不当候选）
_CANDIDATE_NAMES = ("sglang.exe", "sglang") if os.name == "nt" else ("sglang",)


def interpreter_bin_dir() -> Path:
    """当前解释器的可执行文件目录 —— venv 里就是 ``<venv>/bin``。"""
    return Path(sys.executable).parent


def is_usable(path: Path) -> bool:
    """存在且可执行的普通文件才算数（目录、断链、无 x 位都不算）。"""
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:  # 权限/特殊文件等奇怪情况一律当没找到
        return False


def venv_candidates() -> list[Path]:
    """当前解释器同目录下的 sglang 候选路径（按优先级）。"""
    bin_dir = interpreter_bin_dir()
    return [bin_dir / name for name in _CANDIDATE_NAMES]


def find_sglang(*, prefer_venv: bool = True) -> str | None:
    """返回 sglang 可执行文件路径；找不到返回 ``None``。

    Args:
        prefer_venv: 先查当前解释器（含 venv）同目录。关掉它只剩 PATH 查找，
            测试里用来验证两级顺序。
    """
    if prefer_venv:
        for candidate in venv_candidates():
            if is_usable(candidate):
                return str(candidate)
    return shutil.which("sglang")
