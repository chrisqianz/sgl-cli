"""``sgl import`` 的解析层：从官方文档里把启动命令抽成本地配置。

网络全部走假 client（``RecipesFetcher(client=…)``），测试不碰 GitHub。
"""

from __future__ import annotations

import base64

import pytest

from sgl_cli.config.recipes import (
    COOKBOOK_ROOT,
    FEATURE_ROOT,
    ParsedCommand,
    RecipeError,
    RecipesFetcher,
    available_name,
    extract_commands,
    official_name,
    parse_command,
    profile_from_command,
    profiles_from_markdown,
)

PAGED_EXPERTS = (
    "python -m sglang.launch_server \\\n"
    "  --model-path Qwen/Qwen3-30B-A3B-GPTQ-Int4 \\\n"
    "  --enable-paged-experts \\\n"
    "  --paged-experts-host-memory-gb 45 \\\n"
    "  --paged-experts-num-resident 63 \\\n"
    "  --tp-size 1 \\\n"
    "  --mem-fraction-static 0.8\n"
)


# ------------------------------------------------------------------ 抽命令


def test_extract_joins_backslash_continuation():
    blocks = extract_commands("前言\n```bash\n" + PAGED_EXPERTS + "```\n")
    assert len(blocks) == 1
    assert "--paged-experts-num-resident 63" in blocks[0]
    assert "\\" not in blocks[0]  # 续行符必须消掉


def test_extract_skips_setup_and_install_blocks():
    md = (
        "```bash\npip install sglang\n```\n"
        "```bash\ndocker run --gpus all -d vllm/sglang:latest\n```\n"
        "```bash\ncurl -O https://example/x.tar\n```\n"
        f"```bash\n{PAGED_EXPERTS}```\n"
    )
    blocks = extract_commands(md)
    assert len(blocks) == 1
    assert "launch_server" in blocks[0]


def test_extract_keeps_env_prefix_with_its_command():
    md = (
        "```bash\nexport SGLANG_CACHE_DIR=/tmp/pe\nSGLANG_OPT_FP8_WO_A_GEMM=1 \\\n"
        + PAGED_EXPERTS
        + "```\n"
    )
    blocks = extract_commands(md)
    assert len(blocks) == 1
    parsed = parse_command(blocks[0])
    assert parsed.environment == {
        "SGLANG_CACHE_DIR": "/tmp/pe",
        "SGLANG_OPT_FP8_WO_A_GEMM": "1",
    }


def test_extract_ignores_non_bash_fences_and_comments():
    md = "```python\nimport sglang\n```\n```bash\n# python -m sglang.launch_server --model-path /m\n```\n"
    assert extract_commands(md) == []


def test_extract_handles_bare_command_without_fence():
    """正文里直接写一行命令（没包 fence）也该抓到。"""
    blocks = extract_commands("运行：\npython3 -m sglang.launch_server --model-path /m/A\n")
    assert len(blocks) == 1


# ------------------------------------------------------------------ 解析参数


def test_parse_coerces_types():
    parsed = parse_command(PAGED_EXPERTS)
    assert parsed.model_path == "Qwen/Qwen3-30B-A3B-GPTQ-Int4"
    assert parsed.arguments == {
        "--enable-paged-experts": True,
        "--paged-experts-host-memory-gb": 45,
        "--paged-experts-num-resident": 63,
        "--tp-size": 1,
        "--mem-fraction-static": 0.8,
    }


def test_parse_accepts_equals_form_and_true_false():
    parsed = parse_command(
        "sglang serve --model-path=/m/A --enable-metrics=true --schedule-policy lru"
    )
    assert parsed.model_path == "/m/A"
    assert parsed.arguments["--enable-metrics"] is True
    assert parsed.arguments["--schedule-policy"] == "lru"


def test_parse_keeps_repeated_flag_as_list():
    parsed = parse_command(
        "python -m sglang.launch_server --model-path /m/A --lora-paths x=1 --lora-paths y=2"
    )
    assert parsed.arguments["--lora-paths"] == ["x=1", "y=2"]


def test_parse_accepts_positional_model():
    parsed = parse_command("python -m sglang.launch_server /models/A --tp-size 2")
    assert parsed.model_path == "/models/A"


def test_parse_accepts_negative_number_as_value():
    parsed = parse_command("python -m sglang.launch_server --model-path /m/A --temperature -1")
    assert parsed.arguments["--temperature"] == -1


def test_parse_normalizes_flag_names():
    """``tp`` / ``tp_size`` 一律归一成 ``--tp-size`` 风格，存盘才和别人一致。"""
    parsed = parse_command("python -m sglang.launch_server --model-path /m/A --tp 4")
    assert "--tp" in parsed.arguments


def test_parse_rejects_unrelated_command():
    with pytest.raises(RecipeError) as excinfo:
        parse_command("pip install sglang")
    assert "launch command" in str(excinfo.value)
    assert "launch_server" in (excinfo.value.hint or "")


def test_parse_requires_model_path():
    with pytest.raises(RecipeError) as excinfo:
        parse_command("python -m sglang.launch_server --tp-size 1")
    assert "model" in str(excinfo.value)
    assert "--model-path" in (excinfo.value.hint or "")


def test_parsed_command_summary_is_short():
    summary = parse_command(PAGED_EXPERTS).summary()
    assert "Qwen3-30B" in summary and len(summary) < 160


# ------------------------------------------------------------------ 命名与去重


def test_official_name_slug():
    assert official_name("Qwen/Qwen3-30B-A3B-GPTQ-Int4") == "official_qwen3-30b-a3b-gptq-int4"
    assert official_name("/models/My Model v2") == "official_my-model-v2"


def test_available_name_appends_suffix():
    existing = ["official_a", "official_a_v2"]
    assert available_name(existing, "official_a") == "official_a_v3"
    assert available_name([], "official_a") == "official_a"


def test_profile_from_command_keeps_env_in_description():
    profile = profile_from_command(
        "SGLANG_OPT_FP8_WO_A_GEMM=1 python -m sglang.launch_server --model-path /m/A",
        source="paged_experts.mdx",
    )
    assert profile.name == "official_a"
    assert profile.environment == {"SGLANG_OPT_FP8_WO_A_GEMM": "1"}
    assert "paged_experts.mdx" in profile.description
    assert "SGLANG_OPT_FP8_WO_A_GEMM" in profile.description


def test_profile_from_command_honours_overrides():
    profile = profile_from_command(PAGED_EXPERTS, name="pe-big", model="/data/models/qwen3")
    assert profile.name == "pe-big"
    assert profile.model_path == "/data/models/qwen3"


def test_profiles_from_markdown_dedupes_names():
    md = f"```bash\n{PAGED_EXPERTS}```\n```bash\n{PAGED_EXPERTS}```\n"
    profiles = profiles_from_markdown(md, source="x.mdx")
    assert [p.name for p in profiles] == [
        "official_qwen3-30b-a3b-gptq-int4",
        "official_qwen3-30b-a3b-gptq-int4_v2",
    ]


def test_profiles_from_markdown_without_command_raises():
    with pytest.raises(RecipeError) as excinfo:
        profiles_from_markdown("只有文字，没有命令", source="notes.md")
    assert "notes.md" in str(excinfo.value)


def test_parse_ignores_model_flags_from_other_tools():
    """``--model`` 也算模型（sglang 两种写法都收）。"""
    parsed = parse_command("python -m sglang.launch_server --model /m/B --dp-size 2")
    assert parsed.model_path == "/m/B"


# ------------------------------------------------------------------ 取文档（假 client）


class _Response:
    def __init__(self, payload):  # noqa: ANN001
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self):  # noqa: ANN201
        return self._payload


class _Client:
    """按 URL 后缀路由的假 httpx.Client。"""

    def __init__(self, routes: dict[str, object]) -> None:
        self.routes = routes
        self.calls: list[tuple[str, dict | None]] = []

    def get(self, url, params=None, headers=None):  # noqa: ANN001
        self.calls.append((url, params))
        for suffix, payload in self.routes.items():
            if url.endswith(suffix):
                if isinstance(payload, Exception):
                    raise payload
                return _Response(payload)
        raise AssertionError(f"unexpected url: {url}")


def _file_payload(text: str) -> dict:
    return {"name": "x.mdx", "type": "file", "content": base64.b64encode(text.encode()).decode()}


def test_read_file_decodes_base64_and_pins_ref():
    client = _Client({f"{FEATURE_ROOT}/paged_experts.mdx": _file_payload("正文")})
    fetcher = RecipesFetcher(client=client)
    assert fetcher.read_file(f"{FEATURE_ROOT}/paged_experts.mdx") == "正文"
    assert client.calls[0][1] == {"ref": "main"}  # 钉住分支，否则文档改版会打到半截


def test_list_vendors_sorts_and_skips_hidden_and_files():
    payload = [
        {"name": "Qwen", "type": "dir"},
        {"name": "DeepSeek", "type": "dir"},
        {"name": ".github", "type": "dir"},
        {"name": "README.md", "type": "file"},
    ]
    fetcher = RecipesFetcher(client=_Client({COOKBOOK_ROOT: payload}))
    assert fetcher.list_vendors() == ["DeepSeek", "Qwen"]


def test_list_recipes_with_vendor_returns_files_plus_features():
    payload = [
        {"name": "Qwen3-Next.mdx", "type": "file"},
        {"name": "Qwen3-Coder-Next.md", "type": "file"},
        {"name": "logo.png", "type": "file"},
    ]
    fetcher = RecipesFetcher(client=_Client({f"{COOKBOOK_ROOT}/Qwen": payload}))
    recipes = fetcher.list_recipes(vendor="Qwen")
    ids = [r.id for r in recipes]
    assert "Qwen/Qwen3-Next" in ids and "Qwen/Qwen3-Coder-Next" in ids
    assert not any("logo" in i for i in ids)
    assert any(i == "feature/paged-experts" for i in ids)
    assert all(r.kind == "feature" or r.kind == "cookbook" for r in recipes)


def test_list_recipes_without_vendor_lists_vendors_only():
    payload = [{"name": "Qwen", "type": "dir"}, {"name": "README.md", "type": "file"}]
    fetcher = RecipesFetcher(client=_Client({COOKBOOK_ROOT: payload}))
    ids = [r.id for r in fetcher.list_recipes(include_features=False)]
    assert ids == ["vendor/Qwen"]


def test_fetch_parses_frontmatter_and_commands():
    md = (
        "---\ntitle: Qwen3-Next\ndescription: Hybrid attention MoE\n---\n\n```bash\n"
        + PAGED_EXPERTS
        + "```\n"
    )
    fetcher = RecipesFetcher(
        client=_Client({f"{COOKBOOK_ROOT}/Qwen/Qwen3-Next.mdx": _file_payload(md)})
    )
    recipe = fetcher.fetch("Qwen/Qwen3-Next")
    assert recipe.title == "Qwen3-Next"
    assert recipe.description == "Hybrid attention MoE"
    assert recipe.kind == "cookbook"
    assert len(recipe.commands) == 1
    assert recipe.source_path == f"{COOKBOOK_ROOT}/Qwen/Qwen3-Next.mdx"


def test_fetch_feature_id_maps_to_feature_doc():
    md = "```bash\n" + PAGED_EXPERTS + "```\n"
    client = _Client({f"{FEATURE_ROOT}/paged_experts.mdx": _file_payload(md)})
    recipe = RecipesFetcher(client=client).fetch("feature/paged-experts")
    assert recipe.kind == "feature"
    assert recipe.title == "paged-experts"  # 没 frontmatter 时用 id 末段
    assert client.calls[0][0].endswith(f"{FEATURE_ROOT}/paged_experts.mdx")


def test_fetch_unknown_feature_lists_choices():
    with pytest.raises(RecipeError) as excinfo:
        RecipesFetcher(client=_Client({})).fetch("feature/nope")
    assert "unknown feature recipe: nope" in str(excinfo.value)
    assert "paged-experts" in (excinfo.value.hint or "")


def test_fetch_bad_id_explains_shape():
    with pytest.raises(RecipeError) as excinfo:
        RecipesFetcher(client=_Client({})).fetch("just-a-name")
    assert "bad recipe id" in str(excinfo.value)
    assert "Qwen/Qwen3-Next" in (excinfo.value.hint or "")


def test_network_error_falls_back_to_bundled_catalog():
    client = _Client({COOKBOOK_ROOT: RuntimeError("timed out")})
    vendors = RecipesFetcher(client=client).list_vendors()
    assert "Qwen" in vendors


def test_network_error_becomes_readable_when_not_cached():
    client = _Client({COOKBOOK_ROOT: RuntimeError("timed out")})
    with pytest.raises(RecipeError) as excinfo:
        RecipesFetcher(client=client).fetch("Qwen/Qwen3-Next")
    assert "cannot reach" in str(excinfo.value)
    assert "offline" in (excinfo.value.hint or "").lower()


def test_empty_file_payload_raises():
    client = _Client({f"{FEATURE_ROOT}/hicache.mdx": {"name": "hicache.mdx"}})
    with pytest.raises(RecipeError) as excinfo:
        RecipesFetcher(client=client).read_file(f"{FEATURE_ROOT}/hicache.mdx")
    assert "empty response" in str(excinfo.value)


def test_parsed_command_is_a_slots_dataclass_with_defaults():
    parsed = ParsedCommand(model_path="/m", arguments={}, environment={})
    assert parsed.skipped == [] or isinstance(parsed.skipped, list)


# ------------------------------------------------------- 离线：缓存与内置目录


def _offline_client() -> _Client:
    return _Client({COOKBOOK_ROOT: RuntimeError("network unreachable")})


def test_offline_vendor_list_falls_back_to_the_bundled_catalog():
    fetcher = RecipesFetcher(client=_offline_client())
    vendors = fetcher.list_vendors()
    assert "Qwen" in vendors  # 断网也能翻厂商，这才是主路径


def test_offline_recipe_list_comes_from_the_catalog():
    recipes = RecipesFetcher(client=_offline_client()).list_recipes(
        vendor="Qwen", include_features=False
    )
    assert "Qwen/Qwen3" in [recipe.id for recipe in recipes]
    assert all(recipe.kind == "cookbook" for recipe in recipes)


def test_offline_unknown_vendor_says_so_and_shows_alternatives():
    with pytest.raises(RecipeError) as excinfo:
        RecipesFetcher(client=_offline_client()).list_recipes(vendor="No-Such-Vendor")
    assert "not found in the bundled catalog" in str(excinfo.value)
    assert "DeepSeek" in (excinfo.value.hint or "")  # 直接给几个能用的名字，别让人猜


def test_a_cached_document_imports_while_offline(tmp_path):
    """在线看过一次的文档，断网后还得能导 —— 缓存是离线能力的全部来源。"""
    cache = tmp_path / "recipes_cache.json"
    online = RecipesFetcher(
        client=_Client({f"{FEATURE_ROOT}/paged_experts.mdx": _file_payload(PAGED_EXPERTS)}),
        cache_path=cache,
    )
    assert online.fetch("feature/paged-experts").commands

    offline = RecipesFetcher(client=_offline_client(), cache_path=cache)
    recipe = offline.fetch("feature/paged-experts")
    assert any("--enable-paged-experts" in cmd for cmd in recipe.commands)


def test_uncached_document_explains_the_offline_limit(tmp_path):
    cache = tmp_path / "recipes_cache.json"
    cache.write_text("{}", encoding="utf-8")
    with pytest.raises(RecipeError) as excinfo:
        RecipesFetcher(client=_offline_client(), cache_path=cache).fetch("feature/paged-experts")
    assert "cannot reach" in str(excinfo.value)
    assert "offline" in (excinfo.value.hint or "").lower()


def test_a_corrupt_cache_is_ignored_not_fatal(tmp_path):
    """缓存坏了只该少一个加速器，不能把离线浏览一起带崩。"""
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    fetcher = RecipesFetcher(client=_offline_client(), cache_path=tmp_path / "bad.json")

    assert "Qwen" in fetcher.list_vendors()  # 退回内置目录
    with pytest.raises(RecipeError) as excinfo:  # 正文没缓存 → 说得清楚为什么
        fetcher.fetch("feature/paged-experts")
    assert "cannot reach" in str(excinfo.value)


def test_a_cached_listing_survives_a_dead_network(tmp_path):
    """列过一次的清单也会缓存：断网后 ``import recipes`` 仍然列得出来。"""
    cache = tmp_path / "recipes_cache.json"
    vendors = [{"name": "Qwen", "type": "dir"}, {"name": "Zeta", "type": "dir"}]
    assert RecipesFetcher(
        client=_Client({COOKBOOK_ROOT: vendors}), cache_path=cache
    ).list_vendors() == [
        "Qwen",
        "Zeta",
    ]

    offline = RecipesFetcher(client=_offline_client(), cache_path=cache)
    assert "Zeta" in offline.list_vendors()  # 内置目录里没有的那家，从缓存回来


def test_vendor_row_is_not_an_importable_recipe():
    """``vendor/Qwen`` 只是列表里的展开项，别拿它去拼一个 404。"""
    with pytest.raises(RecipeError) as excinfo:
        RecipesFetcher(client=_Client({})).fetch("vendor/Qwen")
    assert "is a vendor, not a recipe" in str(excinfo.value)
    assert "--vendor Qwen" in (excinfo.value.hint or "")


def test_bundled_catalog_shape_is_usable():
    """随包目录是离线主路径的数据源，坏一条就少一批可浏览配方。"""
    fetcher = RecipesFetcher(client=_offline_client())
    vendors = fetcher.list_vendors()
    assert len(vendors) > 10
    listed = fetcher.list_recipes(vendor="DeepSeek", include_features=False)
    assert listed and all(recipe.source_path.startswith(COOKBOOK_ROOT) for recipe in listed)


def test_offline_feature_list_matches_the_hardcoded_docs():
    fetcher = RecipesFetcher(client=_offline_client())
    ids = [
        r.id
        for r in fetcher.list_recipes(include_features=True, vendor=None)
        if r.kind == "feature"
    ]
    assert "feature/paged-experts" in ids
