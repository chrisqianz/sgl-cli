"""参数重要性分层：给参数表一个「先看什么」的稳定答案。

DESIGN §6.4 把参数分成 critical / high / normal / expert 四层。这里只放
**判断规则**，不复制参数数据 —— 同步和随包表都调同一份函数，避免两套口径
互相漂移。

为什么要分层：同步后的 sglang 参数有 500 多条，光按字母序铺开，``--aa``
会排在 ``--tp-size`` 前面；「常用在前」就成了一句空话。分层之后，表单可以
先只铺关键项，其余收进「更多参数」，用户不用知道参数名也能翻到该看的几条。
"""

from __future__ import annotations

#: 起服务必须对的几条：模型、并行、显存、调度、量化、监听地址。
#: 这些错了不是「效果差一点」，而是起不来或直接 OOM。
CRITICAL_FLAGS: frozenset[str] = frozenset(
    {
        "--model-path",
        "--model",
        "--tp-size",
        "--dp-size",
        "--ep-size",
        "--pp-size",
        "--mem-fraction-static",
        "--max-running-requests",
        "--max-total-tokens",
        "--dtype",
        "--quantization",
        "--context-length",
        "--host",
        "--port",
        "--trust-remote-code",
    }
)

#: 重要性排序：数值越小越靠前。
IMPORTANCE_ORDER: dict[str, int] = {
    "critical": 0,
    "high": 1,
    "normal": 2,
    "expert": 3,
}

#: 这些分组是日常启动会看的；其余分组默认 normal，``advanced`` 归 expert。
_HIGH_GROUPS = frozenset(
    {"model", "serving", "parallel", "schedule", "spec", "quant", "observability"}
)


def importance_of(flag: str, group: str = "advanced") -> str:
    """按 flag 与分组给出重要性。

    精确的 critical 名单优先；其余看分组 —— 同一组里没有可靠的「谁更常用」
    信号，就不要假装有，交给 UI 先铺该组、再让人按关键词过滤。
    """
    if flag in CRITICAL_FLAGS:
        return "critical"
    if group == "advanced":
        return "expert"
    if group in _HIGH_GROUPS:
        return "high"
    return "normal"


def importance_rank(value: str | None) -> int:
    """分层名 → 排序数值。未知/空值当 normal，别把老数据排到最末。"""
    return IMPORTANCE_ORDER.get(str(value or "").lower(), IMPORTANCE_ORDER["normal"])
