"""``sgl import`` 端到端：官方启动命令 → ``profiles.json`` → 能被 ``sgl serve`` 用上。

网络用假 fetcher 顶掉；每条断言都跑真实 ``main()``，临时配置目录互相隔离。
"""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from sgl_cli.cli import main
from sgl_cli.config import recipes as recipes_module

LAUNCH = (
    "python -m sglang.launch_server \\\n"
    "  --model-path Qwen/Qwen3-30B-A3B-GPTQ-Int4 \\\n"
    "  --enable-paged-experts \\\n"
    "  --paged-experts-host-memory-gb 45 \\\n"
    "  --tp-size 1\n"
)
OFFICIAL_NAME = "official_qwen3-30b-a3b-gptq-int4"


def run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def cfg(tmp_path: Path) -> list[str]:
    return ["--config-dir", str(tmp_path / "cfg"), "--lang", "en"]


def payload(out: str) -> dict:
    return json.loads(out)


def profile_names(cfg: list[str]) -> list[str]:
    code, out, _ = run(*cfg, "profile", "list", "--json")
    assert code == 0
    return [p["name"] for p in payload(out)["profiles"]]


def user_profile_names(cfg: list[str]) -> list[str]:
    """只数用户档位：随包内置那 8 条会把「导入有没有多存一份」这类断言冲掉。"""
    code, out, _ = run(*cfg, "profile", "list", "--json")
    assert code == 0
    return [p["name"] for p in payload(out)["profiles"] if not p.get("builtin")]


# ------------------------------------------------------------------ 粘贴命令


def test_import_command_saves_profile(cfg):
    code, out, err = run(*cfg, "import", "command", LAUNCH, "--json")
    assert code == 0, err
    saved = payload(out)["saved"]
    assert len(saved) == 1
    profile = saved[0]["profile"]
    assert profile["name"] == OFFICIAL_NAME
    assert profile["environment"] == {}
    assert profile["arguments"]["--enable-paged-experts"] is True
    assert profile["arguments"]["--paged-experts-host-memory-gb"] == 45
    assert OFFICIAL_NAME in profile_names(cfg)


def test_import_command_captures_environment(cfg):
    code, out, err = run(
        *cfg,
        "import",
        "command",
        f"SGLANG_OPT_FP8_WO_A_GEMM=1 {LAUNCH}",
        "--json",
    )
    assert code == 0, err
    assert payload(out)["saved"][0]["profile"]["environment"] == {"SGLANG_OPT_FP8_WO_A_GEMM": "1"}


def test_import_command_honours_name_and_model(cfg):
    code, out, err = run(
        *cfg, "import", "command", LAUNCH, "--name", "pe", "--model", "/data/m", "--json"
    )
    assert code == 0, err
    profile = payload(out)["saved"][0]["profile"]
    assert profile["name"] == "pe" and profile["model_path"] == "/data/m"


def test_import_command_dry_run_writes_nothing(cfg):
    code, out, err = run(*cfg, "import", "command", LAUNCH, "--dry-run", "--json")
    assert code == 0, err
    assert payload(out)["dry_run"] is True
    # 内置档位一直在列表里，只能确认这个新名字没进去
    assert OFFICIAL_NAME not in profile_names(cfg)


def test_import_command_dedupes_repeated_name(cfg):
    run(*cfg, "import", "command", LAUNCH, "--json")
    code, out, err = run(*cfg, "import", "command", LAUNCH, "--json")
    assert code == 0, err
    item = payload(out)["saved"][0]
    assert item["renamed"] is True
    assert item["profile"]["name"] == f"{OFFICIAL_NAME}_v2"


def test_import_command_force_overwrites_same_name(cfg):
    run(*cfg, "import", "command", LAUNCH, "--json")
    code, out, err = run(
        *cfg, "import", "command", LAUNCH, "--name", "pe", "--json"
    )  # 先另存一个，再用 --force 覆盖它
    assert code == 0, err
    code, out, err = run(*cfg, "import", "command", LAUNCH, "--name", "pe", "--force", "--json")
    assert code == 0, err
    item = payload(out)["saved"][0]
    assert item["renamed"] is False and item["profile"]["name"] == "pe"


def test_import_command_reads_stdin(cfg, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(LAUNCH))
    code, out, err = run(*cfg, "import", "command", "--json")
    assert code == 0, err
    assert payload(out)["saved"][0]["profile"]["name"] == OFFICIAL_NAME


def test_import_command_without_anything_fails(cfg, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    code, out, err = run(*cfg, "import", "command")
    assert code == 2
    assert "nothing to import" in out + err


def test_import_command_rejects_non_launch_text(cfg):
    code, out, err = run(*cfg, "import", "command", "pip install sglang")
    assert code == 1
    assert "import failed" in out + err
    assert "launch_server" in out + err  # hint 要说清期望长什么样


def test_import_command_warns_about_unknown_flags(cfg, monkeypatch):
    class _Stub:
        def unknown_arguments(self, flags):  # noqa: ANN001, ANN002
            return ["--made-up"]

        sglang_version = "1.0.0"

    monkeypatch.setattr("sgl_cli.cli.commands.import_cmds.get_schema_manager", lambda: _Stub())
    code, out, err = run(*cfg, "import", "command", LAUNCH)
    assert code == 0, err
    assert "--made-up" in out + err and "1.0.0" in out + err


def test_import_survives_broken_schema(cfg, monkeypatch):
    """参数表读坏了也不能把导入弄失败（导入是主路径）。"""

    def _boom():
        raise RuntimeError("schema broken")

    monkeypatch.setattr("sgl_cli.cli.commands.import_cmds.get_schema_manager", _boom)
    code, out, err = run(*cfg, "import", "command", LAUNCH, "--json")
    assert code == 0, err
    assert OFFICIAL_NAME in profile_names(cfg)


# ------------------------------------------------------------------ 本地文件


def test_import_file_markdown(cfg, tmp_path):
    doc = tmp_path / "notes.md"
    doc.write_text(f"启动方式：\n\n```bash\n{LAUNCH}```\n", encoding="utf-8")
    code, out, err = run(*cfg, "import", "file", str(doc), "--json")
    assert code == 0, err
    assert payload(out)["saved"][0]["profile"]["name"] == OFFICIAL_NAME


def test_import_file_json_profile(cfg, tmp_path):
    doc = tmp_path / "p.json"
    doc.write_text(
        json.dumps(
            {
                "name": "from-json",
                "model_path": "/models/a",
                "arguments": {"--tp-size": 2},
                "environment": {"SGLANG_CACHE_DIR": "/tmp/c"},
            }
        ),
        encoding="utf-8",
    )
    code, out, err = run(*cfg, "import", "file", str(doc), "--json")
    assert code == 0, err
    profile = payload(out)["saved"][0]["profile"]
    assert profile["name"] == "from-json"
    assert profile["environment"] == {"SGLANG_CACHE_DIR": "/tmp/c"}


def test_import_file_json_list(cfg, tmp_path):
    doc = tmp_path / "many.json"
    doc.write_text(
        json.dumps(
            [
                {"name": "a", "model_path": "/m/a"},
                {"name": "b", "model_path": "/m/b"},
            ]
        ),
        encoding="utf-8",
    )
    code, out, err = run(*cfg, "import", "file", str(doc), "--json")
    assert code == 0, err
    assert [i["profile"]["name"] for i in payload(out)["saved"]] == ["a", "b"]


def test_import_file_bad_json_reports_readable_error(cfg, tmp_path):
    doc = tmp_path / "bad.json"
    doc.write_text("{not json", encoding="utf-8")
    code, out, err = run(*cfg, "import", "file", str(doc))
    assert code == 1
    assert "not valid JSON" in out + err


def test_import_file_missing(cfg):
    code, out, err = run(*cfg, "import", "file", "/nope/notes.md")
    assert code == 1
    assert "file not found" in out + err


def test_import_file_without_launch_command(cfg, tmp_path):
    doc = tmp_path / "empty.md"
    doc.write_text("只有散文，没有命令", encoding="utf-8")
    code, out, err = run(*cfg, "import", "file", str(doc))
    assert code == 1
    assert "no launch command in this document" in out + err and "empty.md" in out + err


# ------------------------------------------------------------------ 官方配方


class _FakeFetcher:
    """替身：只记录调用，不碰 GitHub。"""

    def __init__(self, *, recipes=(), recipe=None, fail_with=None):  # noqa: ANN001
        self._recipes = list(recipes)
        self._recipe = recipe
        self._fail = fail_with

    def list_recipes(self, *, vendor=None, include_features=True):  # noqa: ANN001, ANN002
        self.vendor = vendor
        if self._fail:
            raise self._fail
        return self._recipes

    def fetch(self, recipe_id):  # noqa: ANN001, ANN002
        self.fetched = recipe_id
        if self._fail:
            raise self._fail
        return self._recipe


def _install(monkeypatch, fetcher):  # noqa: ANN001
    monkeypatch.setattr("sgl_cli.cli.commands.import_cmds.RecipesFetcher", lambda **kw: fetcher)
    return fetcher


def test_import_recipes_lists(cfg, monkeypatch):
    fetcher = _install(
        monkeypatch,
        _FakeFetcher(
            recipes=[
                recipes_module.Recipe(
                    id="feature/paged-experts",
                    kind="feature",
                    source_path="docs/docs/advanced_features/paged_experts.mdx",
                    title="Paged Experts",
                    commands=["python -m sglang.launch_server --model-path /m"],
                )
            ]
        ),
    )
    code, out, err = run(*cfg, "import", "recipes", "--vendor", "Qwen", "--json")
    assert code == 0, err
    assert fetcher.vendor == "Qwen"
    recipes = payload(out)["recipes"]
    assert recipes[0]["id"] == "feature/paged-experts"
    assert recipes[0]["commands"]  # JSON 里带着命令，脚本可直接用


def test_import_recipes_renders_table(cfg, monkeypatch):
    _install(
        monkeypatch,
        _FakeFetcher(
            recipes=[
                recipes_module.Recipe(
                    id="Qwen/Qwen3-Next",
                    kind="cookbook",
                    source_path="docs/cookbook/autoregressive/Qwen/Qwen3-Next.mdx",
                    title="Qwen3-Next",
                )
            ]
        ),
    )
    code, out, err = run(*cfg, "import", "recipes")
    assert code == 0, err
    assert "Qwen/Qwen3-Next" in out + err and "cookbook" in out + err


def test_import_recipes_empty(cfg, monkeypatch):
    _install(monkeypatch, _FakeFetcher(recipes=[]))
    code, out, err = run(*cfg, "import", "recipes")
    assert code == 0
    assert "no importable official recipes" in out + err


def test_import_recipe_saves_official_command(cfg, monkeypatch):
    recipe = recipes_module.Recipe(
        id="feature/paged-experts",
        kind="feature",
        source_path="docs/docs/advanced_features/paged_experts.mdx",
        title="Paged Experts",
        commands=[LAUNCH],
    )
    fetcher = _install(monkeypatch, _FakeFetcher(recipe=recipe))
    code, out, err = run(*cfg, "import", "recipe", "feature/paged-experts", "--json")
    assert code == 0, err
    assert fetcher.fetched == "feature/paged-experts"
    assert payload(out)["saved"][0]["profile"]["name"] == OFFICIAL_NAME
    assert OFFICIAL_NAME in profile_names(cfg)


def test_reimporting_same_recipe_updates_in_place(cfg, monkeypatch):
    """同一份官方配方重导两次 = 就地更新一次，不多存一排 ``_v2``。

    真机上导入 Qwen3-Next 那份文档跑了两遍，配置里留下 ``official_…_v1 … _v12``
    十几个几乎同名的档位 —— 用户看到的是「一键拿官方配置」 produces 一堆垃圾。
    """
    recipe = recipes_module.Recipe(
        id="feature/paged-experts",
        kind="feature",
        source_path="docs/docs/advanced_features/paged_experts.mdx",
        title="Paged Experts",
        commands=[LAUNCH],
    )
    _install(monkeypatch, _FakeFetcher(recipe=recipe))

    first = run(*cfg, "import", "recipe", "feature/paged-experts", "--json")
    assert first[0] == 0, first[2]
    assert payload(first[1])["saved"][0]["updated"] is False

    second = run(*cfg, "import", "recipe", "feature/paged-experts", "--json")
    assert second[0] == 0, second[2]
    assert payload(second[1])["saved"][0]["updated"] is True
    assert user_profile_names(cfg) == [OFFICIAL_NAME]  # 没有 _v2


def test_reimport_picks_up_changed_official_arguments(cfg, monkeypatch):
    recipe = recipes_module.Recipe(
        id="feature/paged-experts",
        kind="feature",
        source_path="docs/docs/advanced_features/paged_experts.mdx",
        title="Paged Experts",
        commands=[LAUNCH],
    )
    fetcher = _install(monkeypatch, _FakeFetcher(recipe=recipe))
    run(*cfg, "import", "recipe", "feature/paged-experts", "--json")

    # 官方文档把并行度改了：重导一次就该跟上，而不是留两条互相矛盾的档位
    fetcher._recipe = recipes_module.Recipe(
        id=recipe.id,
        kind=recipe.kind,
        source_path=recipe.source_path,
        title=recipe.title,
        commands=[LAUNCH.replace("--tp-size 1", "--tp-size 8")],
    )
    code, out, err = run(*cfg, "import", "recipe", "feature/paged-experts", "--json")
    assert code == 0, err
    assert payload(out)["saved"][0]["updated"] is True

    code, out, _ = run(*cfg, "profile", "show", OFFICIAL_NAME, "--json")
    assert payload(out)["arguments"]["--tp-size"] == 8


def test_reimport_multi_command_recipe_stays_two_profiles(cfg, monkeypatch):
    """一份文档里两条命令（不同精度）本来就该并存；重导后仍然只有这两条。"""
    recipe = recipes_module.Recipe(
        id="Qwen/Two",
        kind="cookbook",
        source_path="docs/cookbook/autoregressive/Qwen/Two.mdx",
        title="Two",
        commands=[
            LAUNCH,
            LAUNCH.replace("--model-path Qwen/Qwen3-30B-A3B-GPTQ-Int4", "Qwen/Qwen3-30B-A3B-FP8"),
        ],
    )
    _install(monkeypatch, _FakeFetcher(recipe=recipe))
    run(*cfg, "import", "recipe", "Qwen/Two", "--json")
    after_first = user_profile_names(cfg)
    assert len(after_first) == 2

    run(*cfg, "import", "recipe", "Qwen/Two", "--json")
    assert user_profile_names(cfg) == after_first


def test_import_command_without_recipe_identity_still_duplicates(cfg):
    """粘贴的命令没有稳定身份，只能每次都新增 —— 但有配方身份的不会。"""
    run(*cfg, "import", "command", LAUNCH, "--json")
    run(*cfg, "import", "command", LAUNCH, "--json")
    names = user_profile_names(cfg)
    assert len(names) == 2
    assert names[1] == f"{OFFICIAL_NAME}_v2"


def test_import_recipe_without_id_asks_which(cfg):
    code, out, err = run(*cfg, "import", "recipe")
    assert code == 2
    assert "which recipe" in out + err


def test_import_recipe_without_launch_command(cfg, monkeypatch):
    recipe = recipes_module.Recipe(
        id="Qwen/X", kind="cookbook", source_path="docs/cookbook/autoregressive/Qwen/X.mdx"
    )
    _install(monkeypatch, _FakeFetcher(recipe=recipe))
    code, out, err = run(*cfg, "import", "recipe", "Qwen/X")
    assert code == 1
    assert "no sglang launch command found" in out + err


def test_import_network_error_is_readable(cfg, monkeypatch):
    _install(
        monkeypatch,
        _FakeFetcher(fail_with=recipes_module.RecipeError("cannot reach GitHub", hint="url")),
    )
    code, out, err = run(*cfg, "import", "recipes")
    assert code == 1
    assert "import failed" in out + err and "cannot reach GitHub" in out + err


# ------------------------------------------------------------------ 接线


def test_import_unknown_kind_is_usage_error(cfg):
    code, out, err = run(*cfg, "import", "nonsense")
    assert code == 2
    assert "nonsense" in out + err


def test_help_mentions_import(cfg):
    code, out, err = run(*cfg, "--help")
    assert code == 0
    assert "import" in out + err


def test_imported_profile_is_startable(cfg, tmp_path, monkeypatch):
    """导进来的东西必须真能启动：dry-run 里要看到官方那条参数。

    两件事要钉住：① 存进配置的 stub 必须**可执行**，否则 discovery 的
    `path.is_file() and os.access(path, os.X_OK)` 会正当拒掉它；② PATH 扫干净，
    否则本机碰巧装了 sglang 时这个测试会“因为别的原因”绿掉，满盘都看不出它在骗人。
    """
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    binary = tmp_path / "venv" / "bin" / "sglang"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)
    assert run(*cfg, "config", "set", "sglang.binary", str(binary))[0] == 0
    run(*cfg, "import", "command", LAUNCH, "--json")
    code, out, err = run(*cfg, "serve", "--profile", OFFICIAL_NAME, "--dry-run", "--json")
    assert code == 0, err
    plan = payload(out)
    assert plan["binary"] == str(binary)  # 真的用了我们指定的那个，而不是 PATH 上的
    assert plan["model_path"] == "Qwen/Qwen3-30B-A3B-GPTQ-Int4"
    assert plan["arguments"]["--enable-paged-experts"] is True
    # 不拦，但要把「哪条本地表不认识」透出来给看板/脚本（具体内容取决于本机
    # 那张表同步过没有，所以只钉契约，不钉内容）
    assert "unknown_arguments" in plan
    assert plan["arguments"]["--paged-experts-host-memory-gb"] == 45
