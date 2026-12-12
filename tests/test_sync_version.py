"""同步参数表时怎么知道 sglang 的版本。

sglang 1.0.0 的 ``--version`` 只吐 usage（ADR 128），照原来那样抓就永远得到
``sglang ?``，参数表单的标题也就没了“这是哪个版本的参数表”这个关键信息。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from sgl_cli.config import sync
from sgl_cli.system import discovery

USAGE_ONLY = "usage: sglang [-h] {serve,version,print-style} ...\n"


def _fake_run(monkeypatch, text: str) -> None:
    monkeypatch.setattr(
        sync.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=text, stderr="")
    )


def test_probe_falls_back_to_package_metadata(tmp_path, monkeypatch) -> None:
    binary = tmp_path / "sglang"
    _fake_run(monkeypatch, USAGE_ONLY)
    monkeypatch.setattr(discovery, "interpreter_bin_dir", lambda: tmp_path)
    monkeypatch.setattr("importlib.metadata.version", lambda name: "1.0.0")

    assert sync._probe_version(str(binary)) == "1.0.0"


def test_probe_still_reads_a_real_version_line(tmp_path, monkeypatch) -> None:
    _fake_run(monkeypatch, "sglang, version 0.9.9\n")
    assert sync._probe_version(str(tmp_path / "sglang")) == "0.9.9"


def test_metadata_is_readable_without_loading_the_table_first(tmp_path) -> None:
    """先读 ``source`` / ``sglang_version`` 也必须拿到真值，不能是默认的「bundled / ?」。

    这些元数据是 ``_ensure_loaded()`` 顺带填的，属性自己不调它 —— 于是「谁先读」
    决定看到什么：参数表单表头就是先读版本号的，同步过的表会被报成
    ``sglang ? · 随包精简表``，而下面那些分组计数（走了 ``list_all_arguments``）
    却是全量的，同一屏自相矛盾。
    """
    import json

    from sgl_cli.config.schemas import SchemaManager

    directory = tmp_path / "cfg"
    directory.mkdir(parents=True)
    (directory / "sglang_arguments.json").write_text(
        json.dumps(
            {
                "version": 1,
                "source": "synced-1.0.0",
                "sglang_version": "1.0.0",
                "generated_at": "2026-12-11T00:00:00+00:00",
                "arguments": {
                    "--tp-size": {"type": "int", "group": "parallel", "flags": ["--tp-size"]}
                },
            }
        ),
        encoding="utf-8",
    )

    schema = SchemaManager(config_dir=directory)
    assert schema.source == "synced-1.0.0"  # 没先调 list_all_arguments()
    assert schema.sglang_version == "1.0.0"
    assert schema.generated_at == "2026-12-11T00:00:00+00:00"


def test_metadata_is_ignored_for_a_foreign_venv(tmp_path, monkeypatch) -> None:
    """不是同一个 venv 就别报元数据里的版本 —— 那比空白更误人。"""
    monkeypatch.setattr(discovery, "interpreter_bin_dir", lambda: tmp_path / "other-venv/bin")
    monkeypatch.setattr("importlib.metadata.version", lambda name: "1.0.0")

    assert sync._version_from_metadata(str(tmp_path / "sglang")) is None


def test_metadata_failure_is_silent(tmp_path, monkeypatch) -> None:
    def boom(name: str) -> str:
        raise LookupError(name)

    monkeypatch.setattr(discovery, "interpreter_bin_dir", lambda: tmp_path)
    monkeypatch.setattr("importlib.metadata.version", boom)

    assert sync._version_from_metadata(str(Path(tmp_path) / "sglang")) is None


# --------------------------------------------------------------- 类型识别（真机回归）
#
# ``_TYPE_RE`` 拿说明里第一个 ``(...)`` 当类型，而 sglang 的说明里混着
# ``(K)``、``(GiB)`` 这类正当括号 —— ``--enable-paged-experts`` 曾被判成类型
# ``k``、``--paged-experts-host-memory-gb`` 判成 ``gib``，两个关键开关在表单里
# 全退化成自由文本框：要勾的东西勾不了。

_HELP_WITH_JUNK_TYPES = """
usage: sglang serve [-h]

  --enable-paged-experts  Keep only --paged-experts-num-resident (K) routed experts per MoE layer on the GPU and page the rest.
  --paged-experts-host-memory-gb GiB Pinned host memory (GiB) for the experts of all MoE layers with --enable-paged-experts.
  --radix-eviction-policy {lru,lfu,slru,priority} The eviction policy of radix trees. 'lru' stands for Least Recently Used.
  --some-count (INT) Number of things to keep.
  --weight-loader-drop-cache-after-load Dont need the cache (dontneed) after loading.
  --enable-eplb Balance experts across ranks.
  --no-shared-cache Use separate caches per request.
"""


def _parsed():
    return sync.parse_help(_HELP_WITH_JUNK_TYPES)


def test_k_paren_is_not_a_type_and_enable_is_a_toggle():
    assert _parsed()["--enable-paged-experts"]["type"] == "bool"


def test_gib_unit_becomes_numeric():
    assert _parsed()["--paged-experts-host-memory-gb"]["type"] == "float"


def test_choices_still_win_over_garbage():
    assert _parsed()["--radix-eviction-policy"]["type"] == "choice"


def test_int_metavar_is_trusted():
    assert _parsed()["--some-count"]["type"] == "int"


def test_unrecognized_paren_no_longer_becomes_a_type():
    assert _parsed()["--weight-loader-drop-cache-after-load"]["type"] == "str"


def test_enable_and_no_prefixes_are_toggles():
    parsed = _parsed()
    assert parsed["--enable-eplb"]["type"] == "bool"
    assert parsed["--no-shared-cache"]["type"] == "bool"
