"""模型 + 硬件 → 启动参数建议（L3：参数顾问）。

L1/L2 解决的是「参数在哪、叫什么」；这里解决「我该填多少」。用户不该为了
一个 7B 模型去背 ``tp-size`` 该填 1 还是 2，也不该知道 80G 卡上
``mem-fraction-static`` 留多少。能从模型目录和 GPU 探测推出来的，就先推。

这里刻意**只建议少数几条**（并行度、静态显存占比），不替用户打开投机解码、
专家并行这些会影响正确性/吞吐的开关。推荐错了要能一眼看懂、一键改掉，
而不是把一堆猜测塞进档位。
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: 名字里的参数量：``Qwen2.5-7B`` / ``DeepSeek-V3-671B`` / ``8x7B``。
_SIZE_B = re.compile(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])")
_SIZE_X = re.compile(r"(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])")

_BYTES_PER_PARAM = {
    "int4": 0.55,
    "4bit": 0.55,
    "gptq": 0.55,
    "awq": 0.55,
    "int8": 1.1,
    "8bit": 1.1,
    "fp8": 1.0,
}


@dataclass(slots=True)
class ModelFacts:
    """从目录名 / config.json / 权重文件推出来的模型事实。"""

    params_b: float | None = None
    is_moe: bool = False
    quant: str = ""
    source: str = ""
    #: 目录真实存在时权重文件的实际体积（GiB）。名字推算会漏掉不量化的大块
    #: （embed / lm_head / PLE 表），有它就用它。
    weights_gib: float | None = None

    @property
    def bytes_per_param(self) -> float:
        text = f"{self.quant} {self.source}".lower()
        for key, value in _BYTES_PER_PARAM.items():
            if key in text:
                return value
        return 2.0


@dataclass(slots=True)
class Recommendation:
    #: 直接采纳的建议：只放「不填就起不来 / 明显不优」的参数（并行度、静态显存占比）。
    arguments: dict[str, Any] = field(default_factory=dict)
    #: 需要用户点头才采纳的参数：MoE 的 ``--ep-size`` / ``--enable-dp-attention``
    #: 这类开关改的是吞吐与正确性的取舍，不是「能不能起来」。自动打开它们等于
    #: 替用户做了一个他不认识的优化决定，所以只在确认屏上单独问一句。
    optional: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    facts: ModelFacts = field(default_factory=ModelFacts)

    @property
    def has_any(self) -> bool:
        return bool(self.arguments or self.optional)


def inspect_model(model_path: str) -> ModelFacts:
    """读模型目录 + 名字，得出参数量/MoE/量化。目录不存在就只看名字。"""
    path = Path(str(model_path)).expanduser()
    facts = ModelFacts(source=str(model_path))
    config = _read_config(path)
    if config:
        facts.is_moe = _is_moe(config)
        facts.quant = _quant_of(config)
    name = path.name or str(model_path)
    from_name = _params_from_name(name)
    if from_name:
        facts.params_b = from_name
    if path.is_dir():
        total = _weights_bytes(path)
        if total:
            facts.weights_gib = total / 2**30
            if facts.params_b is None and facts.bytes_per_param > 0:
                params = total / facts.bytes_per_param / 1e9
                if 0.05 <= params <= 2000:
                    facts.params_b = round(params, 2)
    if facts.is_moe is False and _looks_moe(name):
        facts.is_moe = True
    if not facts.quant:
        facts.quant = _quant_from_name(name)
    return facts


def recommend_arguments(
    model_path: str,
    *,
    gpu_count: int | None = None,
    gpu_memory_gib: float | None = None,
    detect_gpu: bool = True,
) -> Recommendation:
    """按模型规模和 GPU 给 ``--tp-size`` / ``--mem-fraction-static`` 建议。

    ``gpu_count`` / ``gpu_memory_gib`` 显式传入时不做探测（测试与脚本用）。
    """
    facts = inspect_model(model_path)
    notes: list[str] = []
    if detect_gpu and (gpu_count is None or gpu_memory_gib is None):
        detected_count, detected_mem = detect_gpus()
        gpu_count = gpu_count if gpu_count is not None else detected_count
        gpu_memory_gib = gpu_memory_gib if gpu_memory_gib is not None else detected_mem

    if facts.params_b is None and facts.weights_gib is None:
        notes.append("model size unknown; keep the current parallelism settings")
        return Recommendation(notes=notes, facts=facts)
    if not gpu_count or not gpu_memory_gib:
        notes.append("no GPU detected; cannot suggest --tp-size / --mem-fraction-static")
        return Recommendation(notes=notes, facts=facts)

    # 目录在本地就用磁盘上的真实体积。名字推算（35B × 1 字节）会漏掉不量化的
    # 大块 —— Qwen4-35B-A3B-FP8 官方检查点 56 GiB（embed / lm_head / PLE 表都是
    # bf16），名字推算只有 32 GiB，「要几张卡」直接被算错，真机就是这么把用户
    # 引到「这卡装不下 FP8」的误解上的。
    if facts.weights_gib:
        weights_gib = facts.weights_gib
    else:
        weights_gib = (facts.params_b or 0.0) * facts.bytes_per_param * 0.93
    budget = gpu_memory_gib * 0.85 * 0.9
    need = max(1, math.ceil(weights_gib / budget))
    tp = max(1, min(int(gpu_count), need))
    arguments: dict[str, Any] = {"--mem-fraction-static": 0.88 if tp == 1 else 0.85}
    optional: dict[str, Any] = {}
    if tp > 1:
        arguments["--tp-size"] = tp
    if tp < need:
        notes.append(
            _short_of_vram_note(facts, weights_gib, need, gpu_memory_gib, gpu_count, optional)
        )
    if facts.is_moe and gpu_count >= 8:
        # 专家并行是「多卡 MoE 的常见优化」，但它会改变路由与显存布局：官方配方
        # 里带才该开。所以放进 optional，让用户点头，而不是悄悄塞进档位。
        optional.update({"--ep-size": int(gpu_count), "--enable-dp-attention": True})
        notes.append(
            f"MoE model: consider --ep-size {gpu_count} and --enable-dp-attention "
            "if the model's official recipe uses them"
        )
    return Recommendation(arguments=arguments, optional=optional, notes=notes, facts=facts)


def _short_of_vram_note(
    facts: ModelFacts,
    weights_gib: float,
    need: int,
    gpu_memory_gib: float,
    gpu_count: int,
    optional: dict[str, Any],
) -> str:
    """显存装不下时该说的那句话。

    MoE 且主机内存装得下专家时给出**可执行**的出路，而不是 ``expect OOM or
    enable offload/quantization`` 这种正确的废话。真机触发：Qwen4-35B-A3B-FP8
    （磁盘 53 GiB）在 5090 上只被告知「需要 2 张卡」，用户反问「sglang 不是支持
    LRU 把 MoE 换页到 CPU 吗」—— 是的：``--enable-paged-experts`` 支持块量化 FP8
    （``paged_experts/formats.py`` 的 ``Fp8BlockFormat``），官方 16 GB 配方走的就是
    这条路；推荐却不知道，还把体积估小了。

    换页开关进 ``optional``（用户点头才采纳）：它换的是吞吐（CPU↔GPU 搬运），
    且与投机解码 / EPLB 互斥（``paged_experts/method.py`` 会直接拒绝），
    悄悄塞进档位等于替用户做了一个他不认识的调用。
    """
    base = (
        f"weights ≈ {weights_gib:.0f} GiB — holding them all needs about {need} GPUs at "
        f"{gpu_memory_gib:.0f} GiB; only {gpu_count} visible"
    )
    if not facts.is_moe:
        return f"{base} — expect OOM or enable offload/quantization"
    host_gib = detect_host_memory_gib()
    if host_gib is None or host_gib < weights_gib * 0.9:
        # 主机内存连专家都装不下，换页也救不了：别给一条必挂的可选项。
        return f"{base} — expect OOM, or enable offload/quantization"
    host_store = max(8, min(int(host_gib) - 8, math.ceil(weights_gib)))
    optional["--enable-paged-experts"] = True
    optional["--paged-experts-host-memory-gb"] = host_store
    return (
        f"{base}; this is MoE — the routed experts can page to CPU RAM with "
        f"--enable-paged-experts (one GPU can serve; supported for common checkpoints "
        f"incl. block-quantized FP8; not together with --speculative-algorithm or "
        f"--enable-eplb). Host has ~{host_gib:.0f} GiB RAM: "
        f"--paged-experts-host-memory-gb {host_store}"
    )


def _probe_gpu() -> dict[str, Any]:
    """一次 GPU 探测的原始结果；失败给空 dict（探测失败不该挡任何路）。"""
    try:
        from ..system import get_prober

        return dict(get_prober().probe().gpu or {})
    except Exception as exc:  # noqa: BLE001
        logger.debug("GPU probe failed: %s", exc)
        return {}


def detect_gpus() -> tuple[int | None, float | None]:
    """返回 ``(GPU 数, 单卡显存 GiB)``；探测失败给 ``(None, None)``。"""
    gpu = _probe_gpu()
    devices = gpu.get("devices") or []
    if not devices:
        return None, None
    count = len(devices)
    total_mib = gpu.get("memory_total")
    if total_mib:
        return count, float(total_mib) / count / 1024
    per_device = devices[0].get("memory_total")
    if per_device:
        return count, float(per_device) / 1024
    return count, None


def detect_gpu_names() -> list[str]:
    """本机 GPU 名字（``NVIDIA GeForce RTX 5090 D``）。

    官方 Deploy 面板按硬件 id 分格子（``rtx5090`` / ``h200`` / ``mi355x``…），
    导入配方时拿这个名字去对格子，用户就不用自己说「我有 5090」。
    """
    devices = _probe_gpu().get("devices") or []
    return [str(device.get("name") or "") for device in devices if device.get("name")]


def detect_host_memory_gib() -> float | None:
    """主机内存总量（GiB）；探测失败给 ``None``（探测失败不该挡推荐）。

    MoE 的 CPU 换页建议要拿它 sizing ``--paged-experts-host-memory-gb``：
    主机内存装不下专家时，换页也救不了，就不该把可选项递出去。
    """
    try:
        import psutil

        return float(psutil.virtual_memory().total) / 2**30
    except Exception:  # noqa: BLE001 - psutil 缺席的老环境还有 /proc 这张牌
        pass
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(r"MemTotal:\s+(\d+)\s+kB", text)
    return int(match.group(1)) / 1024 / 1024 if match else None


def summary(recommendation: Recommendation) -> str:
    """一行给人看的建议，菜单/确认屏用。"""
    facts = recommendation.facts
    bits: list[str] = []
    if facts.params_b:
        bits.append(f"{facts.params_b:g}B")
    if facts.is_moe:
        bits.append("MoE")
    if facts.quant:
        bits.append(facts.quant.upper())
    if facts.weights_gib:
        # 磁盘实际体积：和名字推算不一致时，用户至少看得懂推荐是按哪个算的
        bits.append(f"{facts.weights_gib:.0f} GiB on disk")
    args = " ".join(f"{flag} {value}" for flag, value in sorted(recommendation.arguments.items()))
    head = " · ".join(bits) or "model"
    return f"{head} → {args}" if args else head


def optional_summary(recommendation: Recommendation) -> str:
    """可选项那一行（``--ep-size 8 --enable-dp-attention``），没有可选项给空串。"""
    return " ".join(
        f"{flag} {value}".rstrip() for flag, value in sorted(recommendation.optional.items())
    )


def _read_config(path: Path) -> dict[str, Any]:
    if not path.is_dir():
        return {}
    try:
        data = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _is_moe(config: dict[str, Any]) -> bool:
    for key in ("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"):
        try:
            if int(config.get(key) or 0) > 1:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _quant_of(config: dict[str, Any]) -> str:
    quant = config.get("quantization_config")
    if isinstance(quant, dict):
        for key in ("quant_method", "quant_type", "format"):
            value = quant.get(key)
            if value:
                return str(value).lower()
    for key in ("quantization", "quant_method"):
        value = config.get(key)
        if value:
            return str(value).lower()
    return ""


def _quant_from_name(name: str) -> str:
    lowered = name.lower()
    for key in ("gptq", "awq", "fp8", "int4", "int8", "4bit", "8bit"):
        if key in lowered:
            return key
    return ""


def _looks_moe(name: str) -> bool:
    # ``30B-A3B`` / ``671B-A37B``：总参数量后面跟 ``A<激活参数>B`` 就是 MoE。
    # 前面的分隔符（``-`` / ``_``）允许缺省，``A3B`` 这种紧贴写法也要认出来。
    return bool(re.search(r"[aA]\s*\d+(?:\.\d+)?\s*[bB](?![a-zA-Z])|\bmoe\b|mixture", name))


def _params_from_name(name: str) -> float | None:
    stack = _SIZE_X.search(name)
    if stack:
        return float(stack.group(1)) * float(stack.group(2))
    match = _SIZE_B.search(name)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _weights_bytes(path: Path) -> int:
    """权重文件总字节数（分片全算）。目录里没权重文件给 0。"""
    total = 0
    for pattern in ("*.safetensors", "*.bin", "*.pt", "*.pth"):
        for item in path.glob(pattern):
            try:
                total += item.stat().st_size
            except OSError:
                continue
    return total
