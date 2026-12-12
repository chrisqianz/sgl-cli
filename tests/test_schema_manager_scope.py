"""参数表的缓存粒度：表按配置目录存，缓存就不能是进程级的。

起因（真事，只在装了 sglang 的机器上暴露）：``get_schema_manager()`` 曾挂
``@lru_cache(maxsize=1)`` 自称「进程级单例」，进程里第一个问它的人定调。于是
``sgl --config-dir <临时目录> serve --model X -- --json`` 用的是 ``~/.config/sgl-cli``
里那份同步出来的大表（565 条）—— ``--json`` 不在那份表里，gate 判它「sglang 不认识」，
退出码 2 直接拦下启动，而这条命令本来完全合法（``--json`` 是 sgl-cli 自己的开关）。
同一进程里连跑两条命令也是同一个坑：第二条换了 ``--config-dir``，表还留在第一条的目录。
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from sgl_cli.config import ConfigManager, get_config, get_schema_manager, set_config


def _write_table(config_dir: Path, flag: str, source: str) -> None:
    """伪造一份「从本机 sglang 同步来」的表（只放一个独有参数，便于分辨读的是哪份）。"""
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "sglang_arguments.json").write_text(
        json.dumps(
            {
                "source": source,
                "sglang_version": "9.9.9",
                "arguments": {flag: {"type": "int", "group": "advanced"}},
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture
def isolated_config() -> Iterator[None]:
    """测试之间不共享配置单例（``get_schema_manager`` 走的就是它）。"""
    saved = get_config()
    yield
    set_config(saved)


def test_schema_manager_follows_the_config_dir(tmp_path: Path, isolated_config) -> None:
    """换配置目录必须换表。进程级缓存会让第二条命令继续吃第一条的表。"""
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    _write_table(dir_a, "--only-in-a", "sync:venv-a")
    _write_table(dir_b, "--only-in-b", "sync:venv-b")

    set_config(ConfigManager(config_dir=dir_a))
    assert get_schema_manager().get_argument_info("--only-in-a") is not None

    set_config(ConfigManager(config_dir=dir_b))
    schema = get_schema_manager()
    assert schema.get_argument_info("--only-in-b") is not None, "表必须跟到 B 目录"
    assert schema.get_argument_info("--only-in-a") is None, "A 目录独有的参数不该漏过来"


def test_synced_table_visible_only_after_invalidation(tmp_path: Path, isolated_config) -> None:
    """同一实例内只读一次文件（memo），同步完必须显式作废，否则等于白同步。"""
    config = ConfigManager(config_dir=tmp_path / "cfg")
    set_config(config)
    assert config.schema_manager.get_argument_info("--brand-new") is None

    _write_table(tmp_path / "cfg", "--brand-new", "sync:installed")
    assert config.schema_manager.get_argument_info("--brand-new") is None, "memo：不重读文件"

    config.invalidate_schema_cache()
    assert config.schema_manager.get_argument_info("--brand-new") is not None, "作废后必须重读"
