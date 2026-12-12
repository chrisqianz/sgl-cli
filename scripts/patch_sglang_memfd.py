#!/usr/bin/env python3
"""给 sglang PR #55182 检出打本地补丁：paged experts 的 memfd shim（Python 3.12）。

上游 ``srt/layers/moe/paged_experts/store.py`` 直接调 ``os.memfd_create`` —— 那是
更高版本 Python 的 API，3.12 上 ``AttributeError``，真机表现为权重加载 94% 时
worker 崩掉、watchdog 杀树（exit=-9）。上游其他 memfd 调用点都有
``hasattr(os, "memfd_create")`` 守卫，唯独这个文件漏了。

补丁在模块装载时用 glibc 的 ``memfd_create``（glibc >= 2.27）补齐同名函数与
``MFD_CLOEXEC`` 常量，行为与上游其他调用点一致。上游修复合并后删掉即可。

用法（服务器）::

    cd /home/chrisqian/sgl-cli && PYTHONPATH=src .venv/bin/python scripts/patch_sglang_memfd.py [sglang-src 路径]
"""

from __future__ import annotations

import pathlib
import sys

DEFAULT_SRC = pathlib.Path("/home/chrisqian/sglang-src")
TARGET = pathlib.Path("python/sglang/srt/layers/moe/paged_experts/store.py")
ANCHOR = "logger = logging.getLogger(__name__)\n"
SHIM = """

# --- local patch: paged experts pinned store on Python 3.12 (no os.memfd_create) ---
# 上游其他调用点（layerwise_offload 等）都有 hasattr(os, "memfd_create") 守卫，
# 只有这个文件漏了；venv 是 3.12，用 glibc 同名 wrapper（glibc >= 2.27）补齐，
# 行为一致。上游修复合并后删掉这一块。
if not hasattr(os, "memfd_create"):
    import ctypes

    def _memfd_create(name, flags=0):
        libc = ctypes.CDLL(None, use_errno=True)
        fd = int(libc.memfd_create(name.encode("utf-8"), ctypes.c_uint(flags)))
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err), name)
        return fd

    os.memfd_create = _memfd_create  # type: ignore[attr-defined]
if not hasattr(os, "MFD_CLOEXEC"):
    os.MFD_CLOEXEC = 1  # type: ignore[attr-defined]
# --- end local patch ----------------------------------------------------------------

"""


def main() -> int:
    src_root = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SRC
    path = src_root / TARGET
    if not path.is_file():
        print(f"FAIL: 找不到 {path}")
        return 2
    text = path.read_text(encoding="utf-8")
    if "local patch" in text:
        print(f"已经打过补丁，跳过: {path}")
        return 0
    if ANCHOR not in text:
        print(f"FAIL: 锚点变了，人工看一眼 {path}")
        return 2
    path.write_text(text.replace(ANCHOR, ANCHOR + SHIM, 1), encoding="utf-8")
    print(f"patched: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
