"""把 sglang **官方启动配方**导成本地档位（对标 vllm-cli 的 ``config/recipes_parser.py``）。

官方来源（``sgl-project/sglang@main``，走 GitHub contents API）：

- ``docs/cookbook/autoregressive/<厂商>/<模型>.mdx`` —— 每个模型的官方部署配方
- ``docs/docs/advanced_features/<特性>.mdx`` —— 特性文档里的示例命令，
  MoE 专家换页（``--enable-paged-experts`` 那套 LRU 卸载）就在这里

导入的产物就是一个档位（``profiles.json`` 里的一条），名字统一带 ``official_``
前缀。之后的用法是「选中这个配置文件 → 启动」，用户不需要手抄任何参数 —— 这是
本项目的核心路径，参数只是官方文档里那条命令的副产品。

网络只出现在 :class:`RecipesFetcher` 里；命令解析（:func:`parse_command`、
:func:`extract_commands`）是纯函数，可以离线粘贴官方文档里那条命令直接导入。
"""

from __future__ import annotations

import base64
import json
import logging
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlencode

from ..errors import SglCliError
from .profiles import Profile
from .schemas import _bundled_path, normalize_flag

logger = logging.getLogger(__name__)

REPO = "sgl-project/sglang"
REF = "main"
API_ROOT = f"https://api.github.com/repos/{REPO}/contents"
COOKBOOK_ROOT = "docs/cookbook/autoregressive"
FEATURE_ROOT = "docs/docs/advanced_features"

#: 官方特性文档里与「把权重/KV 挪出显存」直接相关的几篇。``paged-experts`` 排第一：
#: 每层只常驻 K 个路由专家、其余换页到 pinned 内存甚至磁盘，是本项目立项的理由。
FEATURE_DOCS: dict[str, str] = {
    "paged-experts": "paged_experts.mdx",
    "expert-parallelism": "expert_parallelism.mdx",
    "hicache": "hicache.mdx",
    "radix-eviction": "radix_eviction_policy.mdx",
    "quantization": "quantization.mdx",
    "model-loading": "model_loading.mdx",
}

OFFICIAL_PREFIX = "official_"

# 这些块不是启动命令，别当配方导入（官方文档里混着大量安装/容器示例）。
_SKIP_HINTS = ("docker", "pip install", "git clone", "curl ", "wget ", "cargo ", "npm ")
# 出现在同一行/同一段里就认为这是一条 sglang 启动命令。
_LAUNCH_TOKENS = ("launch_server",)
_SERVE_TOKENS = ("sglang serve", "sglang  serve")

# ``\`` + 换行 = shell 续行；进 shlex 前必须先清掉（posix 下它会把换行变数据 token）
_CONTINUATION = re.compile(r"\\\s*\n")
_ENV_TOKEN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)
_NUMERIC = re.compile(r"^-?\d+(?:\.\d+)?$")
_NUMBERED_NAME = re.compile(r"^(?P<base>.+?)(?:_v(?P<n>\d+))?$")


class RecipeError(SglCliError):
    """官方配方取不到 / 解析不出可用的启动命令。"""


@dataclass(slots=True)
class DeploymentCell:
    """Deploy 面板里的一格：一套（硬件 × 精度 × 策略）的启动配方。

    新一代 cookbook（Qwen4 这类 day-0 配方）正文里**根本没有命令** —— 正文只有一句
    「Pick your hardware … to generate a single-node launch command」，真正的参数在
    被 ``import`` 进来的 snippet 的 ``cells`` 数组里，由 ``_deployment.jsx`` 现拼。
    本类就是把其中一格还原成一条能直接解析的命令（``env`` 已按官方写法前置）。
    """

    dims: dict[str, str]  # {"hw": "rtx5090", "variant": "35b-a3b", "quant": "fp8", ...}
    command: str
    env: dict[str, str] = field(default_factory=dict)
    verified: bool = False
    warn: str = ""
    labels: dict[str, str] = field(default_factory=dict)  # 维度 id → 面板上的显示名

    def label(self) -> str:
        """``RTX 5090 · FP8 · MTP``：给确认屏与档位说明用，顺序按 hw→quant→strategy。"""
        parts = [
            self.labels.get(key) or self.dims.get(key, "")
            for key in ("hw", "variant", "quant", "strategy")
            if self.dims.get(key)
        ]
        return " · ".join(part for part in parts if part) or "recipe"

    def identity(self) -> str:
        """稳定身份：维度排序后拼起来。

        刻意不用列表下标 —— 换台机器（匹配的硬件不同）第 0 格就不是同一格了，
        按下标就地更新会把用户档位改错。
        """
        return "|".join(f"{key}={self.dims[key]}" for key in sorted(self.dims))


@dataclass(slots=True)
class Recipe:
    """一条官方配方（一个 mdx 文档 + 里面抽出来的启动命令）。

    ``cells`` 只有 Deploy 面板那种文档才有：命令不在正文里，得跟着 ``import``
    去取 snippet。有 ``cells`` 时导入前先按本机硬件挑格子（见 :func:`select_cells`）。
    """

    id: str
    kind: str  # cookbook | feature
    source_path: str
    title: str = ""
    commands: list[str] = field(default_factory=list)
    description: str = ""
    cells: list[DeploymentCell] = field(default_factory=list)

    @property
    def is_official(self) -> bool:
        return True


@dataclass(slots=True)
class ParsedCommand:
    """一条启动命令解析出的三样东西：模型、参数、环境变量。

    ``environment`` 不能丢：官方 MoE 示例里有 ``SGLANG_OPT_FP8_WO_A_GEMM=1``
    这类前缀，只抄参数会丢掉决定成败的开关。
    """

    model_path: str
    arguments: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)

    def summary(self, *, limit: int = 110) -> str:
        """一行摘要，给列表/菜单用；过长就截断，否则把整行顶掉。"""
        text = " ".join(
            [f"--model-path {self.model_path}"]
            + [f"{flag} {value}".rstrip() for flag, value in self.arguments.items()]
        )
        if len(text) <= limit:
            return text
        return text[: max(0, limit - 1)].rstrip() + "…"


# ------------------------------------------------------------------- 纯解析函数


def extract_commands(markdown: str) -> list[str]:
    """从 markdown 里抽出 sglang 启动命令（每个 ```` ``` ```` 块内按续行合并）。

    一行业务说明都不会抽：只认 ``launch_server`` / ``sglang serve``，安装、
    docker、curl 那些设环境的一律丢掉。兵式块里一条都没有时再全文扫一回 ——
    很多人直接把命令粘成正文，不包 fence。
    """
    text = markdown or ""
    commands: list[str] = []
    for block in _FENCE.findall(text):
        commands.extend(_commands_from_block(block))
    if not commands:
        commands = _commands_from_block(text)
    return commands


def _commands_from_block(block: str) -> list[str]:
    # 续行反斜杠先并掉，一条命令就是一行。
    lines = [
        line.strip()
        for line in block.replace("\\\n", " ").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    found: list[str] = []
    pending_env: list[str] = []
    for line in lines:
        lowered = line.lower()
        if _is_env_line(line) and not _is_launch(lowered):
            pending_env.append(line)
            continue
        if not _is_launch(lowered):
            pending_env = []
            continue
        if any(hint in lowered for hint in _SKIP_HINTS):
            pending_env = []
            continue
        found.append(" ".join([*pending_env, line]).strip())
        pending_env = []
    return found


def _is_launch(lowered: str) -> bool:
    return any(token in lowered for token in _LAUNCH_TOKENS) or any(
        token in lowered for token in _SERVE_TOKENS
    )


def _is_env_line(line: str) -> bool:
    if line.startswith("export "):
        return True
    first = line.split(" ", 1)[0]
    return bool(_ENV_TOKEN.match(first))


def parse_command(command: str) -> ParsedCommand:
    """把一条 ``sglang``/``launch_server`` 命令解析成模型 + 参数 + 环境变量。

    支持 ``--flag value``、``--flag=value``、裸布尔 flag、重复 flag（收成列表）、
    ``ENV=VAL`` 前缀与 ``export ENV=VAL``。数字与 true/false 会转成原生类型，
    其余保持字符串 —— 档位里存原生类型，看板与 argv 编译才拿得对。
    """
    try:
        # 续行反斜杠先清掉：shlex 在 posix 下会把 ``\`` + 换行当成被转义的空白，
        # 于是那个换行成了数据 token，下一个 flag 就被当成它的值粘跑了。
        normalized = _CONTINUATION.sub(" ", command or "")
        tokens = shlex.split(normalized.strip(), posix=True)
    except ValueError as exc:  # 引号没闭合之类
        raise RecipeError(f"cannot parse command: {exc}", hint=str(command)) from exc

    index = _launcher_index(tokens)
    if index < 0:
        raise RecipeError(
            "no sglang launch command found",
            hint="expected `python -m sglang.launch_server …` or `sglang serve …`",
        )

    environment = _env_from_prefix(tokens[:index])
    arguments, positional = _arguments_from_tokens(tokens[index + 1 :])
    if positional and positional[0] == "serve":
        positional = positional[1:]

    model_path = _pop_model(arguments, positional)
    if not model_path:
        raise RecipeError(
            "the command has no model path",
            hint="add --model-path /path/to/model, or pass --model when importing",
        )
    return ParsedCommand(model_path=model_path, arguments=arguments, environment=environment)


def _launcher_index(tokens: list[str]) -> int:
    for i, token in enumerate(tokens):
        if token.endswith("launch_server") or token.endswith("launch_server.py"):
            return i
        if token in ("sglang", "sgl") and i + 1 < len(tokens) and tokens[i + 1] == "serve":
            return i
    return -1


def _env_from_prefix(prefix: list[str]) -> dict[str, str]:
    environment: dict[str, str] = {}
    for token in prefix:
        if token == "export":
            continue
        if _ENV_TOKEN.match(token):
            name, _, value = token.partition("=")
            environment[name] = value
    return environment


def _arguments_from_tokens(rest: list[str]) -> tuple[dict[str, Any], list[str]]:
    arguments: dict[str, Any] = {}
    positional: list[str] = []
    i = 0
    while i < len(rest):
        token = rest[i]
        if not token.startswith("-"):
            positional.append(token)
            i += 1
            continue
        if "=" in token:
            flag, raw = token.split("=", 1)
            i += 1
        elif i + 1 < len(rest) and _takes_value(rest[i + 1]):
            flag, raw = token, rest[i + 1]
            i += 2
        else:
            flag, raw = token, None
            i += 1
        key = normalize_flag(flag)
        value: Any = True if raw is None else _coerce(raw)
        if key in arguments:  # 重复 flag → 收成列表（--lora-paths 这类）
            existing = arguments[key]
            arguments[key] = [*existing, value] if isinstance(existing, list) else [existing, value]
        else:
            arguments[key] = value
    return arguments, positional


def _takes_value(token: str) -> bool:
    """下一个 token 是不是当前 flag 的值（负数算值，别的 ``-`` 开头算下一个 flag）。"""
    if _NUMERIC.match(token):
        return True
    return not token.startswith("-")


def _coerce(raw: str) -> Any:
    lowered = raw.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _pop_model(arguments: dict[str, Any], positional: list[str]) -> str:
    for key in ("--model-path", "--model"):
        value = arguments.pop(key, None)
        if value:
            return str(value)
    return positional[0] if positional else ""


# ------------------------------------------------------------------- 组装档位


def official_name(model_path: str) -> str:
    """``/models/Qwen3-30B-A3B-GPTQ-Int4`` → ``official_qwen3-30b-a3b-gptq-int4``。"""
    stem = model_path.rstrip("/").rsplit("/", 1)[-1]
    slug = re.sub(r"[^a-z0-9.-]+", "-", stem.lower()).strip("-.")
    return f"{OFFICIAL_PREFIX}{slug or 'model'}"


def is_official_name(name: str) -> bool:
    return str(name).startswith(OFFICIAL_PREFIX)


def available_name(existing: list[str], base: str) -> str:
    """同名就自动加 ``_v2``/``_v3``，不把用户已经导过的东西顶掉。"""
    taken = set(existing)
    if base not in taken:
        return base
    for n in range(2, 100):
        candidate = f"{base}_v{n}"
        if candidate not in taken:
            return candidate
    raise RecipeError(f"too many profiles named like {base}")


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9.-]+", "-", str(value).lower()).strip("-.")


def distinguish_names(cells: Sequence[DeploymentCell], profiles: list[Profile]) -> None:
    """同一份权重的几格（只差策略）档位名必须不同。

    官方一份表里常见「同一份 NVFP4 权重 × MTP / DFlash2 / 不开投机」三格：模型路径
    相同 → ``official_name`` 算出同一个档位名 → 一批存下去就是后一条盖掉前一条，
    用户看到的是「三格只回来一条」，而且没有任何报错。用策略名区分。
    """
    used: list[str] = []
    for cell, profile in zip(cells, profiles, strict=False):  # 目录缺项就少配一个，别炸导入屏
        name = profile.name
        if name in used:
            suffix = _slug(cell.dims.get("strategy") or cell.dims.get("quant") or "")
            name = f"{name}-{suffix}" if suffix else name
        if name in used:
            name = available_name(used, name)
        used.append(name)
        profile.name = name


def profile_from_command(
    command: str,
    *,
    name: str | None = None,
    model: str | None = None,
    description: str = "",
    source: str = "command",
    recipe: str = "",
) -> Profile:
    """一条命令 → 一个待保存的档位。

    ``recipe`` 是这份配方的稳定身份（``Qwen/Qwen3-Next#0``）。带上它，重导同一份
    官方文档时能就地更新那条档位；不带（粘贴命令）就只能每次都新增。
    """
    parsed = parse_command(command)
    model_path = model or parsed.model_path
    profile_name = name or official_name(model_path)
    note = description or f"imported from {source}"
    if parsed.environment:
        note += f" · env {', '.join(sorted(parsed.environment))}"
    return Profile(
        name=profile_name,
        model_path=model_path,
        arguments=parsed.arguments,
        # 值统一成字符串：存盘 JSON 与 Popen 都只认 str
        environment={str(key): str(value) for key, value in parsed.environment.items()},
        description=note,
        recipe=recipe,
    )


def profiles_from_markdown(
    markdown: str,
    *,
    source: str,
    names: list[str] | None = None,
    model: str | None = None,
    recipe_prefix: str = "",
) -> list[Profile]:
    """一个文档里可能有多条启动命令（不同精度/不同并行度），每条出一个档位。"""
    commands = extract_commands(markdown)
    if not commands:
        if _DEPLOY_PANEL.search(markdown or ""):
            raise RecipeError(
                "this document builds its command in the Deploy panel; nothing to parse in the body",
                hint="import it by id instead so the panel's snippet can be fetched: "
                "`sgl import recipe Vendor/Model`",
            )
        raise RecipeError(
            "no launch command in this document",
            hint=f"looked for `python -m sglang.launch_server` / `sglang serve` in {source}",
        )
    used = list(names or [])
    profiles: list[Profile] = []
    for index, command in enumerate(commands):
        profile = profile_from_command(
            command,
            model=model,
            description="",
            source=source,
            recipe=f"{recipe_prefix}#{index}" if recipe_prefix else "",
        )
        profile.description = f"imported from {source}"
        if profile.name in used:
            profile.name = available_name(used, profile.name)
        used.append(profile.name)
        profiles.append(profile)
    return profiles


# ----------------------------------------------------- Deploy 面板（新一代文档）

#: ``import { config } from "/src/snippets/configs/Qwen/qwen4.jsx";``
_CONFIG_IMPORT = re.compile(
    r"""import\s*\{[^{}]*\bconfig\b[^{}]*\}\s*from\s*["'](?P<path>[^"']+)["']""", re.I
)
#: 正文里出现过这个，就说明「命令在面板里」，报错时才说得出口
_DEPLOY_PANEL = re.compile(r"<\s*(Deployment|Playground)\b")
_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_STRING = re.compile(
    r'"((?:[^"\\\n]|\\.)*)"'  # 双引号（官方 snippet 的主流写法）
    r"|'((?:[^'\\\n]|\\.)*)'"  # 单引号
    r"|`((?:[^`\\]|\\.)*)`"  # 模板字符串（可跨行）
)
_ASSIGN = re.compile(r'(\w+)\s*:\s*"((?:[^"\\\n]|\\.)*)"')
_QUOTED_ASSIGN = re.compile(r'"((?:[^"\\\n]|\\.)*)"\s*:\s*"((?:[^"\\\n]|\\.)*)"')
_VERIFIED = re.compile(r"\bverified\s*:\s*(true|false)")
_NNODES = re.compile(r"\bnnodes\s*:\s*(\d+)")
_WARN = re.compile(r'\bwarn\s*:\s*"((?:[^"\\\n]|\\.)*)"')
_STUB_VALUE = re.compile(r"^(?:<[^>]*>|\{\{.*\}\}|/path/to/.*|\$\{.*\})$")
#: JS 字符串转义表（snippet 里的 JSON 值都写成 ``{\"a\": 1}``）。
_JS_ESCAPES = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "b": "\b",
    "f": "\f",
    "v": "\v",
    "0": "\0",
    '"': '"',
    "'": "'",
    "\\": "\\",
    "/": "/",
}
#: 我们自己的启动流程按配置注入 host/port（``server.host`` / ``server.port``），
#: 文档里那两个 ``{{HOST_IP}}`` / ``{{PORT}}`` 占位没必要冻进档位里。
_HOST_PORT_FLAGS = frozenset({"--host", "--port"})
#: 多机配方在单机工具里跑不了：``<node0-ip>`` 这类值没人替用户填。
_MULTI_NODE_FLAGS = frozenset({"--nnodes", "--node-rank", "--dist-init-addr"})


def _without_comments(js: str) -> str:
    """去掉 ``//`` 与 ``/* */`` 注释（字符串里的 ``/`` 不算）。

    不先去注释会出两种怪事：注释里的英文撇号（``don't``）被当成单引号字符串的
    开头，把后面一整段吞掉；注释里的 ``{`` / ``}`` 让括号配对数错。
    """
    out: list[str] = []
    index = 0
    quote = ""
    while index < len(js):
        char = js[index]
        if quote:
            out.append(char)
            if char == "\\" and index + 1 < len(js):
                out.append(js[index + 1])
                index += 2
                continue
            if char == quote:
                quote = ""
            index += 1
            continue
        if char in "\"'`":
            quote = char
            out.append(char)
            index += 1
            continue
        if char == "/" and index + 1 < len(js):
            nxt = js[index + 1]
            if nxt == "/":
                end = js.find("\n", index)
                index = len(js) if end < 0 else end
                continue
            if nxt == "*":
                end = js.find("*/", index + 2)
                index = len(js) if end < 0 else end + 2
                out.append(" ")
                continue
        out.append(char)
        index += 1
    return "".join(out)


def _literal(text: str, key: str) -> str | None:
    """取 ``key: [ ... ]`` / ``key: { ... }`` 的字面量**内部**文本。

    自己数括号而不是写正则：JS 里字符串能含括号、注释里也有括号，正则一碰到
    ``"a]b"`` 就切错。跳过引号内的内容（含转义）才配得对。
    """
    match = re.search(r"\b" + re.escape(key) + r"\s*:\s*([\[{])", text)
    if not match:
        return None
    opener = match.group(1)
    closer = "]" if opener == "[" else "}"
    depth = 0
    index = match.start(1)
    quote = ""
    while index < len(text):
        char = text[index]
        if quote:
            if char == "\\":
                index += 1
            elif char == quote:
                quote = ""
        elif char in "\"'`":
            quote = char
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return text[match.end(1) : index]
        index += 1
    return None


def _objects(array_body: str) -> list[str]:
    """把 ``[ {…}, {…} ]`` 的 body 切成一个个对象体（不含最外层花括号）。"""
    bodies: list[str] = []
    depth = 0
    start = 0
    quote = ""
    index = 0
    while index < len(array_body):
        char = array_body[index]
        if quote:
            if char == "\\":
                index += 1
            elif char == quote:
                quote = ""
            index += 1
            continue
        if char in "\"'`":
            quote = char
        elif char == "{":
            if depth == 0:
                start = index + 1
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                bodies.append(array_body[start:index])
        index += 1
    return bodies


def _unescape(value: str) -> str:
    """JS 字符串里的 ``\\"`` / ``\\n`` 还原成真字符（snippet 里 JSON 值都是转义写的）。"""
    if "\\" not in value:
        return value
    out: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char == "\\" and index + 1 < len(value):
            out.append(_JS_ESCAPES.get(value[index + 1], value[index + 1]))
            index += 2
            continue
        out.append(char)
        index += 1
    return "".join(out)


def _strings(block: str) -> list[str]:
    """块里所有字符串字面量的**内容**（三种引号都要，官方 snippet 混着写）。"""
    values: list[str] = []
    for match in _STRING.finditer(block):
        raw = next((group for group in match.groups() if group is not None), "")
        values.append(_unescape(raw))
    return values


def _js_map(text: str, key: str) -> dict[str, str]:
    """``key: { "35b-a3b|fp8": "Qwen/…", hardware: "…" }`` → dict。

    两种写法都吃：JS 允许对象 key 不加引号，但 ``modelNames`` 的 key 含 ``|``
    必须加引号 —— 只按 ``hardware: "…"`` 那种抓，模型名会全军覆没，
    于是每条配方的 ``--model-path`` 都退化成厂商默认那一个。
    """
    body = _literal(text, key)
    if body is None:
        return {}
    pairs = dict(_QUOTED_ASSIGN.findall(body))
    pairs.update(_ASSIGN.findall(body))
    return pairs


def _js_string(text: str, key: str) -> str:
    match = re.search(rf'\b{re.escape(key)}\s*:\s*"((?:[^"\\\n]|\\.)*)"', text)
    return match.group(1) if match else ""


def _pretty(id_value: str) -> str:
    """``rtx5090`` → ``RTX5090``、``gpu-16gb`` → ``GPU-16GB``（面板没给 label 时用）。"""
    return id_value.strip().upper() or id_value


def _deployment_labels(js: str) -> dict[str, str]:
    """维度 id → 显示名。硬件取 snippet 的 ``hardware``，精度/策略取 ``matchDims``。"""
    labels: dict[str, str] = {}
    for body in _objects(_literal(js, "hardware") or ""):
        pair = dict(_ASSIGN.findall(body))
        if pair.get("id") and pair.get("label"):
            labels[pair["id"]] = pair["label"]
    for option in _objects(_literal(js, "matchDims") or ""):
        # 维度对象本身没有 label，显示名在它的 options 里；一层层进去取，
        # 不然 dict() 会把同名 key 折叠成最后一项，只有碰巧那一项有名字。
        for item in _objects(_literal(option, "options") or ""):
            pair = dict(_ASSIGN.findall(item))
            if pair.get("id") and pair.get("label"):
                labels.setdefault(pair["id"], pair["label"])
    return labels


def _placeholder_defaults(js: str) -> dict[str, str]:
    """``placeholders: { HOST_IP: { target: "command", default: "0.0.0.0" } }``。

    这些 key 不带引号（JS 标识符），``_ASSIGN`` 抓不到，只能按「名字: {」扫。
    """
    body = _literal(js, "placeholders") or ""
    defaults: dict[str, str] = {}
    for match in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*\{", body):
        default = re.search(
            r'\bdefault\s*:\s*"((?:[^"\\\n]|\\.)*)"', body[match.end() : match.end() + 400]
        )
        if default:
            defaults[match.group(1)] = default.group(1)
    return defaults


def _resolve_value(
    flag: str, value: str, *, placeholders: dict[str, str], model_name: str
) -> str | None:
    """填完占位的值；返回 ``None`` 表示这条 flag 不该进档位。"""
    names = _PLACEHOLDER.findall(value)
    if not names and "${" not in value:
        return value
    if flag in _HOST_PORT_FLAGS:
        return None  # 交给 sgl-cli 的配置，别把文档里的占位冻进档位
    resolved = value
    for name in names:
        token = "{{" + name + "}}"
        if name == "MODEL_NAME":
            if not model_name:
                return None
            resolved = resolved.replace(token, model_name)
            continue
        default = placeholders.get(name, "")
        if not default or _STUB_VALUE.match(default):
            return None  # ``<node0-ip>`` / ``/path/to/…``：填进去必挂，宁可不给
        resolved = resolved.replace(token, default)
    if "${" in resolved or _STUB_VALUE.match(resolved):
        return None
    return resolved


def _split_flag(raw: str) -> tuple[str, str]:
    """``"--tp 1"`` / ``"--flag=value"`` → ``(flag, value)``。"""
    head, _, tail = raw.partition(" ")
    if "=" in head:
        name, _, value = head.partition("=")
        return name, value
    return head, tail.strip()


def _cell_command(
    body: str,
    *,
    base: str,
    models: dict[str, str],
    placeholders: dict[str, str],
    fallback_model: str,
) -> DeploymentCell | None:
    """一个 cell 对象体 → 一格；本机跑不了的格子给 ``None``。"""
    dims = dict(_ASSIGN.findall(_literal(body, "match") or ""))
    nnodes = _NNODES.search(body)
    if nnodes and int(nnodes.group(1)) > 1:
        return None  # 多机格子要人肉填 head 节点 IP，单机工具里起不来
    flags_body = _literal(body, "flags")
    if not flags_body:
        return None
    variant = dims.get("variant", "")
    quant = dims.get("quant", "")
    model_name = (
        models.get(f"{variant}|{quant}")
        or models.get(quant)
        or models.get(variant)
        or fallback_model
    )
    parts: list[str] = []
    for raw in _strings(flags_body):
        name, value = _split_flag(raw.strip())
        if name in _MULTI_NODE_FLAGS:
            continue
        resolved = _resolve_value(name, value, placeholders=placeholders, model_name=model_name)
        if resolved is None:
            continue
        # 带空格的值（``--chat-template-kwargs {"a": false}``）必须引起来，
        # 否则 parse_command 的 shlex 会把它劈成两个 token，后半截变成位置参数。
        parts.append(f"{name} {shlex.quote(resolved)}" if resolved else name)
    if not any(part.startswith(("--model-path", "--model ")) for part in parts):
        return None  # 连模型路径都没有的格子，导进来就是个空档位
    environment: dict[str, str] = {}
    for item in _strings(_literal(body, "env") or ""):
        name, sep, value = item.partition("=")
        if sep and _ENV_TOKEN.match(item):  # 形如 KEY=VALUE；NOT_A_PAIR 这种丢掉
            environment[name] = value
    verified = _VERIFIED.search(body)
    warn = _WARN.search(body)
    prefix = [f"{key}={value}" for key, value in environment.items()]
    return DeploymentCell(
        dims=dims,
        command=" ".join([*prefix, base, *parts]).strip(),
        env=environment,
        verified=bool(verified and verified.group(1) == "true"),
        warn=warn.group(1) if warn else "",
    )


def extract_deployment(js: str) -> list[DeploymentCell]:
    """从 deployment snippet（``export const config = {…}``）还原每一格配方。

    只还原官方 engine 的 python 模式（``sglang serve`` + 前置 env）：本项目是拿本机
    ``sglang`` 起服务的，套一层 ``docker run`` 反而跑不了。
    """
    text = _without_comments(js or "")
    if "cells" not in text:
        return []
    cells: list[DeploymentCell] = []
    labels = _deployment_labels(text)
    for obj in _objects(_literal(text, "cells") or ""):
        cell = _cell_command(
            obj,
            base=_js_string(text, "pythonCommand") or "sglang serve",
            models=_js_map(text, "modelNames"),
            placeholders=_placeholder_defaults(text),
            fallback_model=_js_string(text, "modelName"),
        )
        if cell is None:
            continue
        cell.labels = {key: labels.get(value, _pretty(value)) for key, value in cell.dims.items()}
        cells.append(cell)
    return cells


def _normalized(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def select_cells(
    cells: Sequence[DeploymentCell], *, device_names: Sequence[str] = (), limit: int = 10
) -> tuple[list[DeploymentCell], str]:
    """几十格里挑该导的几格，返回 ``(选中的格子, 依据)``。

    依据决定提示文案：

    - ``"gpu"``：官方表里有本机这块卡的格子（最省事，用户什么都不用挑）；
    - ``"verified"``：本机卡不在官方表里，只导官方标了「已验证」的，并按
      （精度 × 策略）去重 —— 不然 52 格里前 10 条全是同一块卡的排列组合；
    - ``"all"``：官方一格都没验证过，照原样给（仍比让用户手抄文档强）。
    """
    if not cells:
        return [], "all"
    haystack = _normalized(" ".join(device_names))
    if haystack:
        matched = [
            cell
            for cell in cells
            if cell.dims.get("hw") and _normalized(cell.dims["hw"]) in haystack
        ]
        if matched:
            return matched[:limit], "gpu"
    verified = [cell for cell in cells if cell.verified]
    if verified:
        picked: list[DeploymentCell] = []
        seen: set[tuple[tuple[str, str], ...]] = set()
        for cell in verified:
            key = tuple(sorted((k, v) for k, v in cell.dims.items() if k != "hw"))
            if key in seen:
                continue
            seen.add(key)
            picked.append(cell)
        return picked[:limit], "verified"
    return list(cells)[:limit], "all"


# ----------------------------------------------------------------------- 取官方文档


class RecipesFetcher:
    """GitHub contents API 客户端（只在导入时用到，测试里可注入假 client）。

    网络不是前提：每个成功响应都落到 ``cache_path``；完全离线时还能退回随包
    发布的 :file:`data/recipes_catalog.json` 浏览厂商与模型清单。目录能离线看，
    正文只有缓存过的那几篇能离线导入 —— 这一点在错误提示里说清楚，不假装全能。
    """

    def __init__(
        self,
        *,
        client: Any = None,
        timeout: float = 20.0,
        cache_path: Path | None = None,
        catalog_path: Path | None = None,
    ) -> None:
        self._client = client
        self.timeout = timeout
        self.cache_path = cache_path
        self.catalog_path = catalog_path

    # ---- 网络原语 ----

    def _get(self, url: str, *, params: dict[str, Any] | None = None) -> Any:
        key = url + (f"?{urlencode(sorted(params.items()))}" if params else "")
        client = self._client
        if client is None:
            import httpx

            client = httpx.Client(timeout=self.timeout, follow_redirects=True)
        try:
            response = client.get(url, params=params, headers=_headers())
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:  # 网络层什么都可能抛，先看缓存再决定报错
            cached = self._cache_get(key)
            if cached is not None:
                logger.debug("GitHub unreachable, using cached %s: %s", key, exc)
                return cached
            raise RecipeError(
                f"cannot reach {REPO} on GitHub: {exc}",
                hint="offline? the bundled catalog can still list vendors; "
                "cache a recipe once online to import it offline",
            ) from exc
        else:
            self._cache_put(key, payload)
            return payload
        finally:
            if self._client is None and hasattr(client, "close"):
                client.close()

    # ---- 离线缓存 / 内置目录 ----

    def _cache_read(self) -> dict[str, Any]:
        if self.cache_path is None or not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("ignore unreadable recipe cache %s: %s", self.cache_path, exc)
            return {}
        return data if isinstance(data, dict) else {}

    def _cache_get(self, key: str) -> Any:
        return self._cache_read().get(key)

    def _cache_put(self, key: str, payload: Any) -> None:
        if self.cache_path is None:
            return
        try:
            cache = self._cache_read()
            cache[key] = payload
            # 缓存是加速器，不是数据库：别让它无限长。
            if len(cache) > 300:
                cache = dict(list(cache.items())[-300:])
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.cache_path)
        except OSError as exc:
            logger.warning("failed to write recipe cache %s: %s", self.cache_path, exc)

    def _catalog(self) -> dict[str, Any]:
        path = self.catalog_path or _bundled_path("recipes_catalog.json")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("recipe catalog unreadable: %s", exc)
            return {"vendors": {}, "features": []}
        return data if isinstance(data, dict) else {"vendors": {}, "features": []}

    def _catalog_vendors(self) -> dict[str, list[list[str]]]:
        vendors = self._catalog().get("vendors", {})
        return vendors if isinstance(vendors, dict) else {}

    def _list_dir(self, path: str) -> list[dict[str, Any]]:
        payload = self._get(f"{API_ROOT}/{path}")
        if isinstance(payload, dict):  # 单个文件
            return [payload]
        return list(payload)

    def read_file(self, path: str) -> str:
        payload = self._get(f"{API_ROOT}/{path}", params={"ref": REF})
        if isinstance(payload, list):
            if not payload:
                raise RecipeError(f"empty response for {path}")
            payload = payload[0]
        content = payload.get("content") if isinstance(payload, dict) else None
        if not content:
            raise RecipeError(f"empty response for {path}")
        return base64.b64decode(content).decode("utf-8", "replace")

    # ---- 配方列表 ----

    def list_vendors(self) -> list[str]:
        try:
            entries = self._list_dir(COOKBOOK_ROOT)
        except RecipeError:
            return sorted(self._catalog_vendors())
        return sorted(
            str(e["name"])
            for e in entries
            if e.get("type") == "dir" and not e["name"].startswith(".")
        )

    def list_recipes(
        self, *, vendor: str | None = None, include_features: bool = True
    ) -> list[Recipe]:
        """列可导入的配方。不带 ``vendor`` 时只列厂商（一次请求），带上才展开文件。

        网络失败时退回随包目录：仍然能浏览，只是没缓存过的正文导入会明确报错。
        """
        try:
            return self._list_recipes_online(vendor=vendor, include_features=include_features)
        except RecipeError:
            return self._list_recipes_offline(vendor=vendor, include_features=include_features)

    def _list_recipes_online(self, *, vendor: str | None, include_features: bool) -> list[Recipe]:
        recipes: list[Recipe] = []
        if include_features:
            recipes.extend(
                Recipe(id=f"feature/{key}", kind="feature", source_path=f"{FEATURE_ROOT}/{name}")
                for key, name in FEATURE_DOCS.items()
            )
        if vendor:
            for entry in self._list_dir(f"{COOKBOOK_ROOT}/{vendor}"):
                name = str(entry.get("name", ""))
                if not name.endswith((".mdx", ".md")):
                    continue
                stem = name.rsplit(".", 1)[0]
                recipes.append(
                    Recipe(
                        id=f"{vendor}/{stem}",
                        kind="cookbook",
                        source_path=f"{COOKBOOK_ROOT}/{vendor}/{name}",
                        title=stem,
                    )
                )
        else:
            for entry in self._list_dir(COOKBOOK_ROOT):
                if entry.get("type") != "dir":
                    continue
                vendor_name = str(entry["name"])
                recipes.append(
                    Recipe(
                        id=f"vendor/{vendor_name}",
                        kind="vendor",
                        source_path=f"{COOKBOOK_ROOT}/{vendor_name}",
                        title=vendor_name,
                    )
                )
        return recipes

    def _list_recipes_offline(self, *, vendor: str | None, include_features: bool) -> list[Recipe]:
        recipes: list[Recipe] = []
        catalog = self._catalog()
        if include_features:
            features = catalog.get("features") or []
            for item in features:
                if not isinstance(item, (list, tuple)) or len(item) < 2:
                    continue
                key, source_path = str(item[0]), str(item[1])
                recipes.append(
                    Recipe(
                        id=f"feature/{key}",
                        kind="feature",
                        source_path=source_path,
                        title=key,
                    )
                )
        vendors = self._catalog_vendors()
        if vendor:
            files = vendors.get(vendor)
            if files is None:
                raise RecipeError(
                    f"vendor not found in the bundled catalog: {vendor}",
                    hint="available: " + ", ".join(sorted(vendors)[:12]),
                )
            for item in files:
                if not isinstance(item, (list, tuple)) or len(item) < 2:
                    continue
                stem, source_path = str(item[0]), str(item[1])
                recipes.append(
                    Recipe(
                        id=f"{vendor}/{stem}",
                        kind="cookbook",
                        source_path=source_path,
                        title=stem,
                    )
                )
        else:
            for vendor_name in sorted(vendors):
                recipes.append(
                    Recipe(
                        id=f"vendor/{vendor_name}",
                        kind="vendor",
                        source_path=f"{COOKBOOK_ROOT}/{vendor_name}",
                        title=vendor_name,
                    )
                )
        return recipes

    def fetch(self, recipe_id: str) -> Recipe:
        """按 id 取文档正文并抽好启动命令。

        ``feature/paged-experts`` 取特性文档，``Qwen/Qwen3-Next`` 取 cookbook。
        正文里没有命令时再跟一次 Deploy 面板的 snippet import（新一代 day-0 文档
        的参数只在 ``cells`` 里，正文只有一句「Pick your hardware …」）。
        """
        path = self._resolve(recipe_id)
        markdown = self.read_file(path)
        kind = "feature" if recipe_id.startswith("feature/") else "cookbook"
        title = _frontmatter_title(markdown) or recipe_id.rsplit("/", 1)[-1]
        commands = extract_commands(markdown)
        cells: list[DeploymentCell] = []
        if not commands:
            cells = self._deployment_cells(markdown)
            commands = [cell.command for cell in cells]
        if not commands and _DEPLOY_PANEL.search(markdown):
            snippet = _CONFIG_IMPORT.search(markdown)
            raise RecipeError(
                f"{path} builds its launch command in the Deploy panel; "
                "the document body has no command to copy",
                hint=(
                    f"the commands live in {snippet.group('path')} (cells), which this machine "
                    "could not fetch — check the network, or copy one from the panel and use "
                    '`sgl import command "…"`'
                    if snippet
                    else 'copy the command from the Deploy panel and use `sgl import command "…"`'
                ),
            )
        return Recipe(
            id=recipe_id,
            kind=kind,
            source_path=path,
            title=title,
            commands=commands,
            description=_frontmatter_description(markdown),
            cells=cells,
        )

    def _deployment_cells(self, markdown: str) -> list[DeploymentCell]:
        """跟着文档里的 ``import { config } from "…"`` 去取 snippet 并解出格子。

        同一个 import 路径有好几种落盘位置（docs 站点的绝对路径 vs 仓库相对路径），
        逐个试；全落空就交回空列表，让上层给出「命令在面板里」那句人话。
        """
        match = _CONFIG_IMPORT.search(markdown or "")
        if not match:
            return []
        raw = match.group("path").lstrip("/")
        for candidate in (f"docs/{raw}", raw, f"docs/cookbook/{raw}"):
            try:
                js = self.read_file(candidate)
            except RecipeError as exc:
                logger.debug("deployment snippet %s unavailable: %s", candidate, exc)
                continue
            cells = extract_deployment(js)
            if cells:
                logger.debug("deployment recipes from %s: %d cells", candidate, len(cells))
                return cells
        return []

    def _resolve(self, recipe_id: str) -> str:
        if recipe_id.startswith("feature/"):
            key = recipe_id.split("/", 1)[1]
            if key not in FEATURE_DOCS:
                raise RecipeError(
                    f"unknown feature recipe: {key}",
                    hint="available: " + ", ".join(sorted(FEATURE_DOCS)),
                )
            return f"{FEATURE_ROOT}/{FEATURE_DOCS[key]}"
        if recipe_id.startswith("vendor/"):
            # ``sgl import recipes`` 里厂商行只用于展开，不是可导入文档。
            # 以前它会被拼成 .../Qwen.mdx，报一个莫名其妙的 404。
            vendor = recipe_id.split("/", 1)[1]
            raise RecipeError(
                f"{recipe_id} is a vendor, not a recipe",
                hint=f"pick a model under it: `sgl import recipes --vendor {vendor}`",
            )
        vendor, _, stem = recipe_id.partition("/")
        if not vendor or not stem:
            raise RecipeError(
                f"bad recipe id: {recipe_id}",
                hint="use `VENDOR/MODEL` (e.g. Qwen/Qwen3-Next) or `feature/paged-experts`",
            )
        suffix = "" if stem.endswith((".md", ".mdx")) else ".mdx"
        return f"{COOKBOOK_ROOT}/{vendor}/{stem}{suffix}"


def _headers() -> dict[str, str]:
    return {"User-Agent": "sgl-cli", "Accept": "application/vnd.github+json"}


def _frontmatter(markdown: str) -> dict[str, str]:
    if not markdown.startswith("---"):
        return {}
    head = markdown.split("---", 2)[1] if markdown.count("---") >= 2 else ""
    pairs: dict[str, str] = {}
    for line in head.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            pairs[key.strip()] = value.strip().strip("\"'")
    return pairs


def _frontmatter_title(markdown: str) -> str:
    meta = _frontmatter(markdown)
    return meta.get("title") or meta.get("subtitle") or ""


def _frontmatter_description(markdown: str) -> str:
    return _frontmatter(markdown).get("description", "")
