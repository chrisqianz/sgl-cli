"""同步进来的 sglang 参数怎么归组。

这块决定参数表单是「按组翻两下就找到」还是「545 行清单，还是得自己认名字」。
用的样本是从真装的 sglang 1.0.0 ``serve --help`` 里抄下来的真实参数名，
不是编的 —— 编的名字测不出「一个组里塞了 510 条」这种事故。
"""

from __future__ import annotations

import pytest

from sgl_cli.config.sync import _attach_group, _flag_has_token

# 真实 sglang 1.0.0 里最常见的一批参数（从 545 条里抽的样本）
SAMPLE = [
    "--model-path",
    "--tokenizer-path",
    "--served-model-name",
    "--dtype",
    "--trust-remote-code",
    "--load-format",
    "--chat-template",
    "--host",
    "--port",
    "--api-key",
    "--ssl-keyfile",
    "--dist-init-addr",
    "--nnodes",
    "--node-rank",
    "--tp-size",
    "--dp-size",
    "--ep-size",
    "--pp-size",
    "--enable-dp-attention",
    "--moe-a2a-backend",
    "--moe-runner-backend",
    "--attention-backend",
    "--disable-custom-all-reduce",
    "--enable-ep-moe",
    "--mem-fraction-static",
    "--max-running-requests",
    "--max-total-tokens",
    "--chunked-prefill-size",
    "--schedule-policy",
    "--cuda-graph-max-bs-decode",
    "--disable-overlap-schedule",
    "--enable-mixed-chunk",
    "--enable-torch-compile",
    "--page-size",
    "--random-seed",
    "--disable-radix-cache",
    "--hicache-ratio",
    "--kv-cache-dtype",
    "--max-prefill-tokens",
    "--speculative-algorithm",
    "--speculative-num-steps",
    "--speculative-eagle-topk",
    "--speculative-num-draft-tokens",
    "--num-draft-tokens",
    "--quantization",
    "--quantize-and-serve",
    "--kv-canary",
    "--enable-lora",
    "--lora-target-modules",
    "--max-loras",
    "--enable-multimodal",
    "--mm-attention-backend",
    "--allowed-media-domains",
    "--tool-call-parser",
    "--reasoning-parser",
    "--grammar-backend",
    "--stop",
    "--enable-strict-thinking",
    "--enable-metrics",
    "--log-level",
    "--log-requests",
    "--enable-otel-trace",
    "--enable-profile-cuda-graph",
    "--watchdog-timeout",
]


def _group_of(flag: str) -> str:
    entry: dict[str, object] = {}
    _attach_group(entry, flag)
    return str(entry["group"])


@pytest.mark.parametrize(
    ("flag", "group"),
    [
        ("--model-path", "model"),
        ("--tokenizer-path", "model"),
        ("--load-format", "model"),
        ("--host", "serving"),
        ("--api-key", "serving"),
        ("--chat-template", "chat"),
        ("--tool-call-parser", "chat"),
        ("--reasoning-parser", "chat"),
        ("--tp-size", "parallel"),
        ("--enable-dp-attention", "parallel"),
        ("--attention-backend", "parallel"),
        ("--moe-runner-backend", "parallel"),
        ("--nnodes", "serving"),  # 多机进「服务」组（类别描述里写了“多机分布”）
        ("--mem-fraction-static", "schedule"),
        ("--max-running-requests", "schedule"),
        ("--cuda-graph-max-bs-decode", "schedule"),
        ("--random-seed", "schedule"),
        ("--disable-radix-cache", "cache"),
        ("--hicache-ratio", "cache"),
        ("--speculative-num-steps", "spec"),
        ("--num-draft-tokens", "spec"),
        ("--quantization", "quant"),
        ("--enable-lora", "lora"),
        ("--max-loras", "lora"),
        ("--enable-multimodal", "multimodal"),
        ("--allowed-media-domains", "multimodal"),
        ("--enable-metrics", "observability"),
        ("--log-level", "observability"),
        ("--watchdog-timeout", "observability"),
    ],
)
def test_real_sglang_flags_land_in_a_readable_group(flag: str, group: str) -> None:
    assert _group_of(flag) == group


def test_the_dump_stays_small() -> None:
    """绝大多数参数得有组可去，否则表单又变回 545 行清单。"""
    dumped = [flag for flag in SAMPLE if _group_of(flag) == "advanced"]
    assert len(dumped) <= len(SAMPLE) // 10, f"这些参数没组可去：{dumped}"


def test_exact_table_beats_the_keyword_rules() -> None:
    """精确表说了算：bundled 里刻意归好组的参数不能被词元规则抢走。"""
    # ``--kv-cache-dtype`` 按词元会进 cache，精确表里它在 quant
    assert _group_of("--kv-cache-dtype") == "quant"


def test_token_match_is_word_bounded() -> None:
    assert _flag_has_token("--tp-size", "tp")
    assert _flag_has_token("--enable-dp-attention", "dp")
    assert _flag_has_token("--enable-lora", "lora")  # 结尾也算
    assert not _flag_has_token("--draft-model-path", "tp")
    assert not _flag_has_token("--top-k", "tp")
