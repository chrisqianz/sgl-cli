"""``sglang serve`` 参数表的运行时同步（DESIGN §6.2 / ADR-2）。

静态维护一份 SGLang 参数表必然过期：``ServerArgs`` 的字段被拆到十几个
``arg_groups/fields/*.py`` 且随版本增删。因此参数表从**本机安装的 sglang**
``--help`` 解析生成，与 bundled JSON 三方合并（用户覆盖 > 同步结果 > bundled）。

解析器只依赖 ``--help`` 的排版：
- 选项行以 ``--xxx`` / ``-x`` 开头，可能同行含 ``default: X`` / ``{choices}`` / ``type``
- 说明文字缩进续行；空行结束一条
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .ranking import importance_of

logger = logging.getLogger(__name__)

# 一条选项行的开头：允许两个/三个 dash、逗号分隔的别名
_OPT_RE = re.compile(r"^\s{0,4}(-{1,2}[A-Za-z0-9][\w-]*(?:\s*,\s*-{1,2}[\w-]+)*)\s*(.*)$")
_DEFAULT_RE = re.compile(r"default:\s*([^\s,)]+)", re.IGNORECASE)
_CHOICES_RE = re.compile(r"\{([^{}]+)\}")
_TYPE_RE = re.compile(r"\(([A-Za-z]+)\)")

#: 说明里哪个括号词能信成类型。``_TYPE_RE`` 拿的是正文里**第一个** ``(...)``，
#: 而 sglang 的说明里混着 ``(K)``、``(GiB)`` 这类正当括号 —— 照单全收曾造出
#: 21 种乱码类型：``--enable-paged-experts`` 被「…num-resident (K) routed…」判成
#: 类型 ``k``，表单里退化成自由文本框（真机教训：用户要勾的关键开关勾不了，
#: 60 多条 ``--enable-*`` 全在同一个坑里）。
_TYPE_WORDS = {
    "str": "str",
    "string": "str",
    "int": "int",
    "integer": "int",
    "float": "float",
    "double": "float",
    "bool": "bool",
    "boolean": "bool",
}
#: 容量/时间类 metavar 实际是数字，表单该走数字校验而不是文本框。
_UNIT_TYPES = {
    "gib": "float",
    "gb": "float",
    "mb": "float",
    "kb": "float",
    "bytes": "float",
    "seconds": "float",
    "sec": "float",
    "ms": "float",
}


def _classify_type(raw: str, flag: str) -> str:
    """括号词先过白名单；不认识的词**不当类型**，再判开关，其余归 ``str``。"""
    known = _TYPE_WORDS.get(raw.lower()) or _UNIT_TYPES.get(raw.lower())
    if known:
        return known
    # ``--enable-x`` / ``--disable-x`` / ``--no-x`` 在 sglang 里都是 store_true 开关。
    # 能取值的（help 带可信 (INT)/(STR)）在上面白名单就先命中了，不会误判。
    if flag.startswith(("--enable-", "--disable-", "--no-")):
        return "bool"
    return "str"


# 这些是 argparse 自带 / 由 sgl-cli 托管的项，不进参数表
_SKIP_OPTIONS = {"-h", "--help", "--help-all", "--version"}


@dataclass(slots=True)
class SyncResult:
    """一次同步的结果，供 CLI 与 UI 展示。"""

    changed: bool = False
    total: int = 0
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    version: str | None = None
    error: str | None = None
    path: Path | None = None

    def summary(self) -> str:
        if self.error:
            return f"sync failed: {self.error}"
        return (
            f"{self.total} args from sglang {self.version or '?'} · "
            f"+{len(self.added)} -{len(self.removed)} ~{len(self.updated)}"
        )


def run_sglang_help(sglang: str = "sglang", *, timeout: float = 30.0) -> str:
    """执行 ``sglang serve --help`` 并返回原始文本。

    Raises:
        FileNotFoundError: 找不到 sglang 可执行文件。
        RuntimeError: 非零退出或超时无输出。
    """
    try:
        proc = subprocess.run(
            [sglang, "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"sglang executable not found: {sglang}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"`{sglang} serve --help` timed out after {timeout}s") from exc

    text = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    if proc.returncode != 0 and not text.strip():
        raise RuntimeError(f"`{sglang} serve --help` exited {proc.returncode}")
    if "usage:" not in text.lower():
        raise RuntimeError("`sglang serve --help` produced no usage output")
    return text


def parse_help(text: str) -> dict[str, dict[str, Any]]:
    """把 ``--help`` 文本解析成 ``{flag: {type,default,choices,help,...}}``。"""
    args: dict[str, dict[str, Any]] = {}
    lines = text.splitlines()

    i = 0
    while i < len(lines):
        match = _OPT_RE.match(lines[i])
        if not match:
            i += 1
            continue

        flags_raw, rest = match.group(1), match.group(2)
        flags = [f.strip() for f in flags_raw.split(",")]
        primary = next((f for f in flags if f.startswith("--")), flags[0])

        # 收集缩进续行作为说明正文
        help_parts = [rest.strip()] if rest.strip() else []
        i += 1
        while i < len(lines):
            nxt = lines[i]
            if not nxt.strip():
                break
            if _OPT_RE.match(nxt):
                break
            help_parts.append(nxt.strip())
            i += 1

        if primary in _SKIP_OPTIONS:
            continue

        body = " ".join(help_parts)
        type_match = _TYPE_RE.search(body)
        entry: dict[str, Any] = {
            "flags": flags,
            "cli_flag": primary,
            "type": _classify_type(type_match.group(1) if type_match else "", primary),
            "help": body,
            "required": "required" in body.lower() and "(default:" not in body.lower(),
        }
        default_match = _DEFAULT_RE.search(body)
        if default_match:
            entry["default"] = _coerce_default(default_match.group(1), entry["type"])
        choices_match = _CHOICES_RE.search(body)
        if choices_match:
            options = [c for c in choices_match.group(1).split(",") if c.strip()]
            # argparse 的 {True,False} 是布尔而非枚举
            if set(options) in ({"True", "False"}, {"true", "false"}):
                entry["type"] = "bool"
                entry.pop("choices", None)
            else:
                entry["choices"] = [c.strip() for c in options]
                entry["type"] = "choice"
        if entry["type"] == "str" and entry["help"].endswith(
            ("flag", "flag.", "开关")
        ):  # i18n-ignore 解析器后缀匹配，不是 UI 文案
            entry["type"] = "bool"
        # store_true 风格：无值、无 default、说明里出现 "if set"
        if not rest.strip() and "default" not in body.lower() and entry["type"] == "str":
            entry["type"] = "bool"

        _attach_group(entry, primary)
        args[primary] = entry

    return args


def _coerce_default(raw: str, arg_type: str) -> Any:
    value = raw.strip().strip("'\"")
    if value in ("None", "none"):
        return None
    if arg_type == "bool":
        return value.lower() in ("true", "1", "yes")
    if arg_type in ("int", "integer"):
        try:
            return int(value)
        except ValueError:
            return value
    if arg_type in ("float", "double"):
        try:
            return float(value)
        except ValueError:
            return value
    return value


# 分类规则：从 sglang --help 里新认出来的参数靠这个表归组。
#
# 为什么不能只拿精确参数名比：真装的 sglang 1.0.0 有 545 个参数，精确表只能盖到
# 几十个，剩下的全堆进「高级」—— 那就退化成了一个 545 行的清单，用户还是得自己
# 认名字。按词元归类后每个参数都能落在能看懂的组里。
#
# 顺序即优先级：先匹到的组赢。所以上面是专一的（投机、LoRA、多模态），下面是广谱的。
# 词元按「-」分词匹配，``tp`` 不会误匹 ``--tp-`` 以外的 ``--draft-...``。
_GROUP_RULES: list[tuple[str, tuple[str, ...]]] = [
    (
        "spec",
        (
            "speculative",
            "draft",
            "ngram",
            "eagle",
            "dspark",
            "verify",
            "accept",
            "medusa",
            "lookahead",
            "decoupled-spec",
        ),
    ),
    ("lora", ("lora", "loras", "adapter")),
    (
        "multimodal",
        ("mm", "multimodal", "image", "video", "audio", "asr", "encoder", "vlm", "vision", "media"),
    ),
    (
        "chat",
        (
            "tool-call",
            "reasoning",
            "grammar",
            "constrained",
            "sampling",
            "chat-template",
            "completion-template",
            "json-schema",
            "ebnf",
            "thinking",
            "logit-processor",
            "stop",
            "watermark",
        ),
    ),
    (
        "cache",
        (
            "kv",
            "cache",
            "radix",
            "hicache",
            "mamba",
            "swa",
            "replayssm",
            "host-memory",
            "flexkv",
            "lmcache",
        ),
    ),
    (
        "observability",
        (
            "log",
            "metrics",
            "metric",
            "trace",
            "otlp",
            "otel",
            "profil",
            "stats",
            "monitor",
            "verbose",
            "dump",
            "nvtx",
            "latency",
            "bucket",
            "watchdog",
            "torch-compile",
        ),
    ),
    (
        "quant",
        (
            "quant",
            "quantization",
            "quantize",
            "fp8",
            "fp4",
            "fp32",
            "bf16",
            "w8a8",
            "w8a16",
            "w4a16",
            "w4a4",
            "int4",
            "int8",
            "marlin",
            "cutlass",
            "tf32",
            "gemm",
        ),
    ),
    (
        "parallel",
        (
            "tp",
            "dp",
            "ep",
            "pp",
            "moe",
            "expert",
            "experts",
            "nccl",
            "distributed",
            "dist",
            "nnodes",
            "node-rank",
            "numa",
            "gpu",
            "device",
            "world",
            "rank",
            "all-reduce",
            "allreduce",
            "all2all",
            "attention",
            "attn",
            "backend",
            "kernel",
            "deepep",
            "megamoe",
            "megakernel",
            "symm-mem",
            "mscclpp",
            "eplb",
            "overlap",
            "chunk",
        ),
    ),
    (
        "schedule",
        (
            "schedule",
            "scheduler",
            "retraction",
            "running-requests",
            "prefill",
            "decode",
            "batch",
            "queue",
            "page-size",
            "mem-fraction",
            "memory",
            "cuda-graph",
            "cudagraph",
            "graph",
            "max-tokens",
            "max-len",
            "max-running",
            "max-total",
            "max-queued",
            "max",
            "budget",
            "evict",
            "abort",
            "priority",
            "context-length",
            "offload",
            "truncat",
            "timeout",
            "dry-run",
            "seed",
            "random",
        ),
    ),
    (
        "model",
        (
            "model",
            "tokenizer",
            "detokenizer",
            "dtype",
            "trust-remote",
            "revision",
            "download-dir",
            "hf",
            "huggingface",
            "weight",
            "ckpt",
            "checkpoint",
            "adapter",
            "vocab",
            "json-cache",
            "load",
            "loader",
            "config",
            "deterministic",
            "embedding",
            "language",
        ),
    ),
    (
        "serving",
        (
            "host",
            "port",
            "api-key",
            "ssl",
            "grpc",
            "http",
            "http2",
            "uvicorn",
            "fastapi",
            "base-gpu-id",
            "served",
            "route",
            "proxy",
            "disaggregation",
            "instance",
            "session",
            "media",
            "admin",
            "keep-alive",
            "gc",
        ),
    ),
]


def _flag_has_token(flag: str, token: str) -> bool:
    """按 ``-`` 分词看参数名里有没有这个词元（``tp`` 不会命中 ``--draft-model-path``）。"""
    padded = f"-{flag.lstrip('-')}"
    return (
        padded == f"-{token}"
        or padded.startswith(f"-{token}-")
        or padded.endswith(f"-{token}")
        or f"-{token}-" in padded
    )


# 关键参数分组（bundled JSON 里也会写一份；这里只做 UI 排序权重）
_GROUP_HINTS: list[tuple[str, tuple[str, ...]]] = [
    (
        "model",
        (
            "--model-path",
            "--tokenizer-path",
            "--served-model-name",
            "--dtype",
            "--trust-remote-code",
            "--revision",
        ),
    ),
    (
        "serving",
        ("--host", "--port", "--base-gpu-id", "--dist-init-addr", "--nnodes", "--node-rank"),
    ),
    (
        "parallel",
        (
            "--tp-size",
            "--dp-size",
            "--ep-size",
            "--pp-size",
            "--enable-dp-attention",
            "--enable-ep-moe",
            "--moe-a2a-backend",
        ),
    ),
    (
        "schedule",
        (
            "--mem-fraction-static",
            "--max-running-requests",
            "--max-total-tokens",
            "--chunked-prefill-size",
            "--schedule-policy",
            "--schedule-conservativeness",
            "--page-size",
            "--max-prefill-tokens",
        ),
    ),
    (
        "spec",
        (
            "--speculative-algorithm",
            "--speculative-num-steps",
            "--speculative-eagle-topk",
            "--speculative-num-draft-tokens",
        ),
    ),
    (
        "observability",
        (
            "--enable-metrics",
            "--log-level",
            "--log-requests",
            "--enable-request-time-stats-logging",
            "--enable-otel-trace",
        ),
    ),
    # --load-format / --download-dir 是“权重怎么加载”而不是量化，别进 quant
    ("quant", ("--quantization", "--kv-cache-dtype")),
    ("model", ("--load-format", "--download-dir")),
]


def _attach_group(entry: dict[str, Any], flag: str) -> None:
    """给新认出来的参数归组。先看精确表，再走词元规则。"""
    if "group" in entry:
        return
    for group, hints in _GROUP_HINTS:
        if flag in hints:
            entry["group"] = group
            return
    for group, tokens in _GROUP_RULES:
        if any(_flag_has_token(flag, token) for token in tokens):
            entry["group"] = group
            return
    entry["group"] = "advanced"


def priority_of(flag: str) -> int:
    """UI 排序权重：越小越靠前。"""
    for index, (_, hints) in enumerate(_GROUP_HINTS):
        if flag in hints:
            return index
    return len(_GROUP_HINTS) + 1


def sync_arguments(
    target: Path,
    *,
    sglang: str = "sglang",
    bundled: dict[str, Any] | None = None,
    user_overrides: dict[str, Any] | None = None,
) -> SyncResult:
    """同步参数表到 ``target``（三方合并，不覆盖用户手改）。

    Args:
        target: 目标 JSON 路径（``~/.config/sgl-cli/sglang_arguments.json``）。
        sglang: sglang 可执行文件名或路径。
        bundled: 随包发布的基线参数表。
        user_overrides: 用户覆盖层，优先级最高。

    Returns:
        :class:`SyncResult`。同步失败时 ``error`` 非空、文件保持原样。
    """
    result = SyncResult(path=target)
    try:
        help_text = run_sglang_help(sglang)
    except Exception as exc:  # noqa: BLE001 - 降级到 bundled，需要给调用方完整原因
        result.error = str(exc)
        logger.warning("argument sync failed: %s", exc)
        return result

    parsed = parse_help(help_text)
    result.version = detect_version(help_text) or _probe_version(sglang)
    old = _read_existing(target) or _flatten(bundled)

    result.total = len(parsed)
    for flag in parsed:
        if flag not in old:
            result.added.append(flag)
        elif parsed[flag].get("help") != old[flag].get("help"):
            result.updated.append(flag)
    for flag in old:
        if flag not in parsed:
            result.removed.append(flag)

    merged = {flag: _merge(flag, entry, bundled, user_overrides) for flag, entry in parsed.items()}
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sglang_version": result.version,
        "source": f"sync: {sglang} serve --help",
        "arguments": merged,
    }
    if result.added or result.removed or result.updated or not target.exists():
        _write_atomic(target, payload)
        result.changed = True
    return result


def _merge(
    flag: str,
    parsed: dict[str, Any],
    bundled: dict[str, Any] | None,
    overrides: dict[str, Any] | None,
) -> dict[str, Any]:
    entry = dict(parsed)
    base = (bundled or {}).get("arguments", {}).get(flag, {})
    # bundled 提供解析器拿不到的语义（分组、优先级、UI 提示、安全标记）
    for key in (
        "group",
        "priority",
        "importance",
        "category",
        "ui",
        "dangerous",
        "requires_restart",
        "description_key",
    ):
        if key in base:
            entry[key] = base[key]
    entry.setdefault("group", parsed.get("group", "advanced"))
    entry.setdefault("priority", priority_of(flag))
    # 重要性是 UI 的事，但必须由同步层写进表里：bundled 表里没有这个字段，
    # 只靠读表时临时推断的话，同步表与随包表会给出两种排序。
    entry.setdefault("importance", importance_of(flag, str(entry.get("group", "advanced"))))
    if overrides and flag in overrides:
        entry.update(overrides[flag])
    return entry


def _flatten(bundled: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not bundled:
        return {}
    return dict(bundled.get("arguments", {}))


def _read_existing(path: Path) -> dict[str, dict[str, Any]] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("ignore unreadable cached argument table %s: %s", path, exc)
        return None
    return dict(data.get("arguments", {}))


def detect_version(help_text: str) -> str | None:
    """从 help 文本里抓版本号（usage 行常含版本；抓不到返回 None）。"""
    match = re.search(r"sglang[^0-9]{0,12}(\d+\.\d+\.\d+)", help_text, re.IGNORECASE)
    return match.group(1) if match else None


def _probe_version(sglang: str) -> str | None:
    try:
        proc = subprocess.run(
            [sglang, "--version"], capture_output=True, text=True, timeout=15, check=False
        )
    except Exception:  # noqa: BLE001
        return None
    text = (proc.stdout or "") + (proc.stderr or "")
    match = re.search(r"(\d+\.\d+\.\d+)", text)
    if match:
        return match.group(1)
    return _version_from_metadata(sglang)


def _version_from_metadata(sglang: str) -> str | None:
    """sglang 1.0.0 的 ``--version`` 只吐 usage（ADR 128），拿包元数据兼底。

    只在“这个 sglang 跟我们就在同一个 venv 里”时才信元数据：
    比目录不比 resolve()（venv 的 bin/python 是指向基底解释器的软链，
    resolve 后会跳出去），也不信其他环境里的版本 —— 那比空白更误人。
    """
    from importlib.metadata import version

    from ..system.discovery import interpreter_bin_dir

    if Path(sglang).parent != interpreter_bin_dir():
        return None
    try:
        return version("sglang")
    except Exception:  # noqa: BLE001 - 包不存在 / 元数据坏了就当不知道
        return None


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
