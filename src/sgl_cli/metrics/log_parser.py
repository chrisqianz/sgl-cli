"""SGLang stdout 日志解析。

SGLang 的运行时信息大量走 stdout（``logger.info``），而不是 HTTP：

- ``Decode batch. #running-req: 12, #token: 45210, token usage: 0.28, gen throughput (token/s): 412.31, #queue-req: 0``
- ``Prefill batch. #new-seq: 3, #new-token: 1024, #cached-token: 4096, token usage: 0.28, #running-req: 12, #queue-req: 2``
- ``Init: ... memory allocation ...`` / ``Capture cuda graph end. ...`` / ``INFO ... Watchdog caught ...``

这些行是 :func:`sgl_cli.server.logs.parse_line` 的 ``event`` 字段来源，也是
``/metrics`` 被关闭时的兜底数据通路（ADR-4）。解析器必须**纯函数 + 绝不抛异常**。
"""

from __future__ import annotations

import re
from typing import Any

# ``#running-req: 12`` / ``#token: 45210`` / ``token usage: 0.28``
# 真机还有带单位的键：``gen throughput (token/s): 78.93`` —— 括号里是单位、
# 冒号在后面，不跳过这段的话整对 K/V 都会丢（日志兜底的吞吐永远是空）。
_KV_RE = re.compile(
    r"(#?[A-Za-z][A-Za-z0-9_ -]*?)\s*(?:\([^)]*\))?\s*:\s*"
    r"(-?\d+(?:\.\d+)?(?:e[-+]?\d+)?)"
)

# ``Decode batch.`` / ``Prefill batch.`` / ``Disaggregation decode batch.``
_BATCH_RE = re.compile(r"\b(Decode|Prefill|Preempt|Disaggregation\s+\w+\s+batch)\s+batch\.?", re.I)

# 生命周期里程碑（看板显示在 System 面板，排障时最先看这几行）
_MILESTONES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"Capture cuda graph end", re.I), "cuda_graph_captured"),
    (re.compile(r"Capture cuda graph begin", re.I), "cuda_graph_begin"),
    (
        re.compile(r"[Ii]nit.?ized? (?:the )?model|Load weight end|load_model", re.I),
        "weights_loaded",
    ),
    (
        re.compile(r"memory allocation|KV Cache is allocated|max_total_num_tokens", re.I),
        "memory_planned",
    ),
    (re.compile(r"Watchdog caught", re.I), "watchdog"),
    (re.compile(r"[Aa]bort request", re.I), "abort"),
    (re.compile(r"health check|Application startup complete", re.I), "startup_complete"),
    (re.compile(r"CUDA out of memory|OutOfMemoryError", re.I), "oom"),
    (re.compile(r"NCCL (error|timeout)|ncclInternalError", re.I), "nccl_error"),
    (re.compile(r"Address already in use", re.I), "port_conflict"),
)

# 权重/显存规模（``load weight end. ... mem usage=14.2 GB``）
_MEM_USAGE_RE = re.compile(r"(?:mem(?:ory)? usage|weight size)\D{0,6}(\d+(?:\.\d+)?)\s*GB", re.I)
_MAX_TOKENS_RE = re.compile(r"max_total_num_tokens\D{0,4}(\d+)", re.I)


def parse_kv_pairs(text: str) -> dict[str, float]:
    """抽取 ``key: value`` 数字对，键名归一化为 snake_case。

    ``"#running-req"`` → ``"running_reqs"``；``"token usage"`` → ``"token_usage"``。
    """
    out: dict[str, float] = {}
    for raw_key, raw_val in _KV_RE.findall(text):
        key = raw_key.strip().lstrip("#").strip().lower().replace("-", "_").replace(" ", "_")
        if not key:
            continue
        key = re.sub(r"_+", "_", key).strip("_")
        try:
            out[key] = float(raw_val)
        except ValueError:
            continue
    return out


def _normalize_batch_key(key: str) -> str:
    """把日志字段名映射到与 ``/v1/loads`` 一致的命名，减少下游分支。"""
    return {
        "running_req": "num_running_reqs",
        "queue_req": "num_queue_reqs",
        "token": "num_tokens",
        # 真实 sglang 的 decode 行是 ``#full token: 67328``（整批 KV token 数），
        # 不是 ``#token`` —— 只认旧名会让会话窗口的 tok 永远空着。
        "full_token": "batch_tokens",
        "pending_token": "pending_tokens",
        "gen_throughput": "generation_throughput",
        "input_throughput": "prompt_throughput",
        "new_seq": "new_seqs",
        "new_token": "new_tokens",
        "cached_token": "cached_tokens",
    }.get(key, key)


def parse_batch_line(line: str) -> dict[str, Any] | None:
    """解析 Prefill/Decode batch 行。

    Returns:
        ``{"kind": "batch", "phase": "decode"|"prefill", "fields": {...}}``，
        非 batch 行返回 ``None``。
    """
    match = _BATCH_RE.search(line)
    if not match:
        return None
    phase = match.group(1).split()[0].lower()
    fields = {_normalize_batch_key(k): v for k, v in parse_kv_pairs(line[match.end() :]).items()}
    if not fields:
        return None
    return {"kind": "batch", "phase": phase, "fields": fields}


def parse_milestone(line: str) -> dict[str, Any] | None:
    """解析启动/异常里程碑行。"""
    for pattern, name in _MILESTONES:
        if pattern.search(line):
            payload: dict[str, Any] = {"kind": "milestone", "name": name}
            mem = _MEM_USAGE_RE.search(line)
            if mem:
                payload["memory_usage_gb"] = float(mem.group(1))
            cap = _MAX_TOKENS_RE.search(line)
            if cap:
                payload["max_total_tokens"] = int(cap.group(1))
            return payload
    return None


def parse_session_line(line: str) -> dict[str, Any] | None:
    """从日志推断并发会话数（``/metrics`` 缺失时的 ``num_streaming_sessions`` 兜底）。

    SGLang 无稳定的会话计数日志，退而从 batch 行的 running 数与 abort 事件推断，
    由 :class:`~sgl_cli.metrics.sources.LogSource` 做时间衰减。这里只做识别。
    """
    if re.search(r"abort", line, re.I):
        return {"kind": "session", "signal": "abort"}
    if re.search(r"receive request|handle_request|GenerateReqInput", line, re.I):
        return {"kind": "session", "signal": "arrival"}
    return None


def parse_batch_metrics(line: str) -> dict[str, float]:
    """兼容旧调用点：只取 batch 行的数值字段。"""
    event = parse_batch_line(line)
    if not event:
        return {}
    fields: dict[str, float] = dict(event["fields"])
    fields["phase_" + event["phase"]] = 1.0
    return fields


def parse_memory_line(line: str) -> dict[str, float]:
    """兼容旧调用点：从显存/权重行取数值。"""
    event = parse_milestone(line)
    if not event:
        return {}
    out: dict[str, float] = {}
    if "memory_usage_gb" in event:
        out["memory_usage_gb"] = float(event["memory_usage_gb"])
    if "max_total_tokens" in event:
        out["max_total_tokens"] = float(event["max_total_tokens"])
    return out


def parse_line(line: str) -> dict[str, Any] | None:
    """统一入口：batch → milestone → session。"""
    return parse_batch_line(line) or parse_milestone(line) or parse_session_line(line)
