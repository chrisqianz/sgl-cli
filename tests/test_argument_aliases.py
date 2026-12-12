"""参数别名与「你是不是想写 X」。

``sglang serve --help`` 里同一条目常常有几个写法（``--ep-size,
--expert-parallel-size, --ep``）。参数表只按主名建索引的话，用户照官方文档写
别名就会被判成未知参数 —— 而官方文档恰恰是 ``sgl import`` 灌进来的，等于
自己导的东西自己不认识。另一头，用户手敲错了字（``--tp``）时，光说「不认识」
没用，得给出能照抄的那一个。
"""

from __future__ import annotations

import json
from pathlib import Path

from sgl_cli.config.schemas import SchemaManager

_TABLE = {
    "version": 1,
    "source": "synced-test",
    "sglang_version": "9.9.9",
    "arguments": {
        "--ep-size": {
            "type": "int",
            "default": 1,
            "group": "parallel",
            "help": "The expert parallelism size.",
            "flags": ["--ep-size", "--expert-parallel-size", "--ep"],
        },
        "--model-path": {
            "type": "str",
            "group": "model",
            "help": "Path to model weights.",
            "flags": ["--model-path", "--model"],
        },
        "--tp-size": {
            "type": "int",
            "default": 1,
            "group": "parallel",
            "help": "The tensor parallelism size.",
            "flags": ["--tp-size", "--tensor-parallel-size"],
        },
    },
}


def _schema(tmp_path: Path) -> SchemaManager:
    """把一张带别名的表放进配置目录（配置目录那份优先于随包那份）。"""
    directory = tmp_path / "cfg"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sglang_arguments.json").write_text(
        json.dumps(_TABLE, ensure_ascii=False), encoding="utf-8"
    )
    return SchemaManager(config_dir=directory)


def test_alias_resolves_to_primary_entry(tmp_path: Path) -> None:
    schema = _schema(tmp_path)
    assert schema.get_argument_info("--ep").flag == "--ep-size"
    assert schema.get_argument_info("--expert-parallel-size").flag == "--ep-size"
    assert schema.get_argument_info("--model").flag == "--model-path"
    # 主名照旧能用，别名不会把它挤掉
    assert schema.get_argument_info("--ep-size").flag == "--ep-size"


def test_aliases_are_not_reported_as_unknown(tmp_path: Path) -> None:
    schema = _schema(tmp_path)
    assert schema.unknown_arguments({"--ep": 8, "--model": "/m", "tp_size": 4}) == []
    assert schema.validate_argument_name("--tensor-parallel-size") is True


def test_resolve_flag_maps_alias_and_rejects_unknown(tmp_path: Path) -> None:
    schema = _schema(tmp_path)
    assert schema.resolve_flag("ep") == "--ep-size"
    assert schema.resolve_flag("--totally-made-up") is None


def test_suggest_flag_recovers_common_shortforms() -> None:
    """``--tp`` 这类官方文档/老版本里的简写：建议一律给规范名，照抄一定成立。"""
    schema = SchemaManager()  # 随包那份小表，不依赖本机有没有同步过
    assert schema.suggest_flag("--tp") == "--tp-size"
    assert schema.suggest_flag("--dp") == "--dp-size"
    assert schema.suggest_flag("--ep") == "--ep-size"
    assert schema.suggest_flag("--pp") == "--pp-size"


def test_suggest_flag_fixes_typos_but_not_garbage() -> None:
    schema = SchemaManager()
    assert schema.suggest_flag("--tp-siz") == "--tp-size"
    assert schema.suggest_flag("--enable-metric") == "--enable-metrics"
    assert schema.suggest_flag("--mem-fraction") == "--mem-fraction-static"
    # 差太远的别硬凑：给个不相干的参数比不给更误导人
    assert schema.suggest_flag("--totally-made-up") is None


def test_suggest_flag_prefers_alias_target_over_distance(tmp_path: Path) -> None:
    """别名表里的写法（``--enable-hicache``）先按别名解析，不该走「猜」。"""
    directory = tmp_path / "cfg"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sglang_arguments.json").write_text(
        json.dumps(
            {
                "arguments": {
                    "--enable-hierarchical-cache": {
                        "type": "bool",
                        "group": "memory",
                        "flags": ["--enable-hierarchical-cache", "--enable-hicache"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    schema = SchemaManager(config_dir=directory)
    assert schema.get_argument_info("--enable-hicache").flag == "--enable-hierarchical-cache"
    assert schema.unknown_arguments({"--enable-hicache": True}) == []
