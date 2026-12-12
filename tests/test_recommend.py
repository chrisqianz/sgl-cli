"""模型 + 硬件 → 参数建议（L3）。

这里钉的是「推荐错了要能一眼看懂」的几条底线：
* 从名字/``config.json`` 能认出参数量、MoE、量化；
* 显存放不下时说清楚，而不是硬塞一个 ``tp-size``；
* 没有 GPU 时不猜显存参数；
* 量化模型该按更小的权重估算，别把 4bit 当 bf16 算成 OOM。
"""

from __future__ import annotations

import json
from pathlib import Path

from sgl_cli.config.recommend import (
    inspect_model,
    optional_summary,
    recommend_arguments,
    summary,
)


def test_reads_size_and_moe_from_name() -> None:
    facts = inspect_model("/models/DeepSeek-V3-671B-A37B")
    assert facts.params_b == 671
    assert facts.is_moe is True


def test_reads_quantization_from_name() -> None:
    facts = inspect_model("/models/Qwen2.5-32B-Instruct-GPTQ-Int4")
    assert facts.params_b == 32
    assert "gptq" in facts.quant
    assert facts.bytes_per_param < 1


def test_reads_config_json_for_moe_and_quant(tmp_path: Path) -> None:
    model = tmp_path / "some-model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "num_experts": 64,
                "quantization_config": {"quant_method": "fp8"},
            }
        ),
        encoding="utf-8",
    )
    facts = inspect_model(str(model))
    assert facts.is_moe is True
    assert facts.quant == "fp8"


def test_estimates_size_from_weights_when_name_has_none(tmp_path: Path) -> None:
    model = tmp_path / "mystery-checkpoint"
    model.mkdir()
    # bf16：约 2 字节/参数，1GB ≈ 0.5B
    (model / "model-00001-of-00001.safetensors").write_bytes(b"x" * (1_000_000_000))
    facts = inspect_model(str(model))
    assert facts.params_b is not None
    assert 0.4 < facts.params_b < 0.6


def test_small_model_stays_on_one_gpu() -> None:
    rec = recommend_arguments(
        "/models/Qwen2.5-7B", gpu_count=4, gpu_memory_gib=80, detect_gpu=False
    )
    assert "--tp-size" not in rec.arguments
    assert rec.arguments["--mem-fraction-static"] == 0.88


def test_large_model_needs_tensor_parallel() -> None:
    rec = recommend_arguments(
        "/models/Llama-3.1-70B", gpu_count=4, gpu_memory_gib=80, detect_gpu=False
    )
    assert rec.arguments["--tp-size"] == 3
    assert rec.arguments["--mem-fraction-static"] == 0.85


def test_quantized_model_needs_fewer_gpus() -> None:
    full = recommend_arguments(
        "/models/Llama-3.1-70B", gpu_count=4, gpu_memory_gib=80, detect_gpu=False
    )
    quant = recommend_arguments(
        "/models/Llama-3.1-70B-GPTQ-Int4", gpu_count=4, gpu_memory_gib=80, detect_gpu=False
    )
    assert quant.arguments.get("--tp-size", 1) < full.arguments["--tp-size"]


def test_not_enough_gpus_is_explained_not_hidden() -> None:
    rec = recommend_arguments(
        "/models/DeepSeek-V3-671B", gpu_count=8, gpu_memory_gib=80, detect_gpu=False
    )
    assert rec.arguments["--tp-size"] == 8
    assert any("OOM" in note for note in rec.notes)


def test_no_gpu_does_not_guess_memory() -> None:
    rec = recommend_arguments(
        "/models/Qwen2.5-7B", gpu_count=0, gpu_memory_gib=None, detect_gpu=False
    )
    assert rec.arguments == {}
    assert rec.notes


def test_unknown_model_size_is_explained() -> None:
    rec = recommend_arguments("/models/mystery", gpu_count=1, gpu_memory_gib=80, detect_gpu=False)
    assert rec.arguments == {}
    assert any("unknown" in note for note in rec.notes)


def test_summary_is_human_readable() -> None:
    rec = recommend_arguments(
        "/models/Qwen2.5-32B", gpu_count=2, gpu_memory_gib=80, detect_gpu=False
    )
    text = summary(rec)
    assert "32B" in text
    assert "--mem-fraction-static" in text


# ---------------------------------------------------------------- 可选项两档


def test_moe_expert_parallel_is_optional_not_auto() -> None:
    """MoE + 8 卡：``--ep-size`` / ``--enable-dp-attention`` 进 optional，不进 arguments。

    这两个开关改的是吞吐与路由，不是「能不能起来」。自动打开等于替用户做了一个
    他不认识的优化决定，出了事故也看不出是哪一条造成的。
    """
    rec = recommend_arguments(
        "/models/DeepSeek-V3-671B-A37B", gpu_count=8, gpu_memory_gib=80, detect_gpu=False
    )
    assert "--ep-size" not in rec.arguments
    assert "--enable-dp-attention" not in rec.arguments
    assert rec.optional["--ep-size"] == 8
    assert rec.optional["--enable-dp-attention"] is True
    assert any("ep-size" in note for note in rec.notes)


def test_small_model_has_no_optional_switches() -> None:
    rec = recommend_arguments(
        "/models/Qwen2.5-7B", gpu_count=8, gpu_memory_gib=80, detect_gpu=False
    )
    assert rec.optional == {}
    assert rec.has_any is True  # 常规建议还在


def test_dense_model_with_many_gpus_stays_clean() -> None:
    rec = recommend_arguments(
        "/models/Llama-3.3-70B", gpu_count=8, gpu_memory_gib=80, detect_gpu=False
    )
    assert rec.facts.is_moe is False
    assert rec.optional == {}


def test_optional_summary_lists_flags_for_the_confirm_screen() -> None:
    rec = recommend_arguments(
        "/models/DeepSeek-V3-671B-A37B", gpu_count=8, gpu_memory_gib=80, detect_gpu=False
    )
    text = optional_summary(rec)
    assert "--ep-size 8" in text
    assert "--enable-dp-attention" in text
    assert optional_summary(recommend_arguments("/models/x")) == ""


def test_has_any_covers_optional_only_recommendation() -> None:
    from sgl_cli.config.recommend import Recommendation

    assert Recommendation().has_any is False
    assert Recommendation(optional={"--ep-size": 8}).has_any is True


# --------------------------------------------- 磁盘真实体积与 MoE CPU 换页（真机回归）


def _sparse(path: Path, gib: int) -> None:
    """撑出一个「名义 gib 大小」的权重文件：truncate 不落真实数据，测完即删。"""
    with open(path, "wb") as fh:
        fh.truncate(gib * 2**30)


def _fake_checkpoint(tmp_path: Path, gib: int, name: str = "Qwen4-35B-A3B-FP8") -> str:
    model = tmp_path / name
    model.mkdir()
    _sparse(model / "model-00001-of-00002.safetensors", gib // 2)
    _sparse(model / "model-00002-of-00002.safetensors", gib - gib // 2)
    return str(model)


def test_checkpoint_size_comes_from_disk_not_the_name(tmp_path: Path) -> None:
    """目录在本地就按文件真实体积算。

    真机：Qwen4-35B-A3B-FP8 官方检查点 56 GiB（embed / lm_head / PLE 这些不量化的
    部分还是 bf16），「35B × 1 字节」的名字推算只有 32 GiB —— 「要几张卡」当场
    被算错，用户就是被这句引到「这卡装不下 FP8」的误解上的。
    """
    model = _fake_checkpoint(tmp_path, 60)
    facts = inspect_model(model)
    assert facts.weights_gib is not None and 59 < facts.weights_gib < 61
    rec = recommend_arguments(model, gpu_count=1, gpu_memory_gib=32, detect_gpu=False)
    assert any("60" in note for note in rec.notes)  # 用磁盘的 60 GiB，不拿名字推算的 32 GiB 搪塞


def test_moe_with_room_in_ram_offers_cpu_paging(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """MoE + 显存不够 + 主机内存够：给出可执行的换页方案，点头才采纳。

    sglang 的 ``--enable-paged-experts`` 支持块量化 FP8
    （``paged_experts/formats.py`` 的 ``Fp8BlockFormat``），官方 16 GB 配方走的就是
    这条路。推荐以前只会说 "expect OOM"，用户的反问是「sglang 不是支持 LRU 换页吗」。
    """
    import sgl_cli.config.recommend as recommend

    model = _fake_checkpoint(tmp_path, 60)
    monkeypatch.setattr(recommend, "detect_host_memory_gib", lambda: 125.0)
    rec = recommend_arguments(model, gpu_count=1, gpu_memory_gib=32, detect_gpu=False)
    assert rec.optional["--enable-paged-experts"] is True
    assert rec.optional["--paged-experts-host-memory-gb"] == 60
    note = " ".join(rec.notes)
    assert "--enable-paged-experts" in note
    assert "--speculative-algorithm" in note  # 互斥要说死：开换页就得去掉投机
    assert "125" in note


def test_paging_not_offered_when_ram_cannot_hold_experts(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """主机内存连专家都装不下：不给必挂的可选项，退回诚实的 OOM 话术。"""
    import sgl_cli.config.recommend as recommend

    model = _fake_checkpoint(tmp_path, 60)
    monkeypatch.setattr(recommend, "detect_host_memory_gib", lambda: 16.0)
    rec = recommend_arguments(model, gpu_count=1, gpu_memory_gib=32, detect_gpu=False)
    assert "--enable-paged-experts" not in rec.optional
    assert any("OOM" in note for note in rec.notes)


def test_dense_short_of_vram_wording_unchanged(tmp_path: Path) -> None:
    model = tmp_path / "Llama-3.1-70B"
    model.mkdir()
    _sparse(model / "consolidated.safetensors", 140)
    rec = recommend_arguments(str(model), gpu_count=1, gpu_memory_gib=80, detect_gpu=False)
    assert rec.optional == {}
    assert any("expect OOM or enable offload" in note for note in rec.notes)


def test_host_memory_probe_returns_a_number_or_none() -> None:
    from sgl_cli.config.recommend import detect_host_memory_gib

    value = detect_host_memory_gib()
    assert value is None or value > 0
