"""参数表读取与校验（三层来源：用户覆盖 > 运行时同步 > bundled）。"""

from __future__ import annotations

import difflib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

from .ranking import importance_of, importance_rank

logger = logging.getLogger(__name__)

BUNDLED_ARGUMENTS = "sglang_arguments.json"
BUNDLED_CATEGORIES = "argument_categories.json"

#: 参数表超过这个天数没同步，界面上就多说一句「去同步」。**只是提醒**：不自动
#: 跑同步（那要 fork 一次 ``sglang serve --help``，那几秒该由用户自己决定什么时候花）。
STALE_AFTER_DAYS = 30


def normalize_flag(key: str) -> str:
    """把用户写的参数名归一成 sglang 的 ``--kebab-case`` 形态。

    ``sgl serve --set tp-size=4``、菜单里的 ``mem_fraction_static=0.85``、尾巴
    透传 ``-- --tp 4`` 存下的都是不带前导破折号的键（``cli/output.py`` 里会
    ``lstrip("-")``），而参数表以 ``--tp-size`` 为键：查不到就走 ``_naive_cli``
    原样下发，sglang 收到一个裸词 ``tp-size`` 就 argparse 报错、服务起不来。
    归一只放这一个卡口 —— 手工改过的 profiles.json（旧数据）也一起救回来。
    """
    name = str(key).strip().lstrip("-").replace("_", "-")
    return f"--{name}" if name else str(key).strip()


#: 官方文档里的简写 → 规范名。两处用途：
#:
#: 1. 登记成别名，让 ``--tp`` 这种官方 cookbook 里的写法算「认识」（Qwen3-Next 那份
#:    官方文档整篇写的是 ``--tp 8``，判它未知就是自己导进来的东西自己不认识）；
#: 2. 用户敲错字时给一句「你是不是想写 ``--tp-size``」。
#:
#: 建议一律往**规范名**方向引导 —— 照建议写一定成立；而简写本身认不认，
#: 最终仍由 sglang 说了算（它才是权威，我们不假装比它懂）。
_SHORT_FORMS = {
    "--tp": "--tp-size",
    "--dp": "--dp-size",
    "--pp": "--pp-size",
    "--ep": "--ep-size",
}

#: sglang 1.0.1 把几个参数改了名（旧名仍被接受，但只会带警告）。值语义不变的
#: 改名登记成别名：用户照老文档/老配置写旧名时，编译 argv 直接出新名，
#: ``unknown_arguments`` 也不误判。只在新名确实在表里时登记 —— 同步自老版本
#: sglang 的表里旧名才是主名，新名不在表里就别凭空造一个。
_DEPRECATED_FORMS = {
    "--kda-dwdp-size": "--dense-dwdp-size",
    "--max-loaded-loras": "--max-host-loras",
    "--max-loras-per-batch": "--max-device-loras",
    "--lora-eviction-policy": "--device-lora-eviction-policy",
}

#: 弃用但**值语义变了**的写法，只给建议、不做别名解析：
#: ``--enable-shared-experts-attn-tp`` 是布尔开关，新名 ``--shared-experts-tp-size``
#: 要一个整数，自动改写等于替用户编值。让未知参数门禁提示一句，改法由人定。
_DEPRECATED_SUGGEST = {
    "--enable-shared-experts-attn-tp": "--shared-experts-tp-size",
}


@dataclass(slots=True)
class ArgumentInfo:
    """单个 ``sglang serve`` 参数的元数据。"""

    flag: str
    type: str = "str"
    default: Any = None
    choices: list[str] | None = None
    group: str = "advanced"
    priority: int = 99
    #: critical / high / normal / expert。同步表与随包表都走 ``ranking.importance_of``，
    #: 老数据没有这个字段时在装载期补出来，不要求重同步。
    importance: str = "normal"
    help: str = ""
    dangerous: bool = False
    requires_restart: bool = True
    ui: str = "input"  # input | number | select | toggle | textarea
    flags: list[str] = field(default_factory=list)

    @property
    def is_bool(self) -> bool:
        return self.type == "bool"

    @property
    def is_numeric(self) -> bool:
        return self.type in ("int", "integer", "float", "double")

    def cli_value(self, value: Any) -> list[str]:
        """把配置值转成 CLI 片段。

        布尔参数遵循 argparse 的 ``--flag`` / ``--no-flag`` 形态：SGLang 的
        ``ServerArgs`` 大量使用 ``store_true``，因此 ``False`` 时**不传该 flag**，
        而不是传 ``--flag False``（那会被 argparse 拒绝）。
        """
        if value is None:
            return []
        if self.is_bool:
            return [self.flag] if _truthy(value) else []
        if isinstance(value, bool):
            return [self.flag] if value else []
        if isinstance(value, (list, tuple)):
            if not value:
                return []
            return [self.flag, *[str(v) for v in value]]
        return [self.flag, str(value)]


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


class SchemaManager:
    """参数表访问层。

    与 vllm-cli 的 ``SchemaManager`` 同位，但数据来源是**运行时同步**的产物，
    bundled JSON 只是 sglang 未安装时的兜底。
    """

    def __init__(self, config_dir: Path | None = None) -> None:
        self.config_dir = config_dir
        self._arguments: dict[str, ArgumentInfo] | None = None
        #: 别名 → 主名（``--model`` → ``--model-path``、``--ep`` → ``--ep-size``）。
        #: 别名来自 ``sglang serve --help`` 里同一条目的多个写法
        #: （``--ep-size, --expert-parallel-size, --ep``）。只认主名的话，用户照官方
        #: 文档写别名就会被当成未知参数。
        self._aliases: dict[str, str] = {}
        self._categories: dict[str, dict[str, Any]] | None = None
        self._meta: dict[str, Any] = {}

    # ---- 装载 ----

    def _candidate_paths(self) -> list[Path]:
        paths: list[Path] = []
        if self.config_dir is not None:
            paths.append(self.config_dir / BUNDLED_ARGUMENTS)
        paths.append(_bundled_path(BUNDLED_ARGUMENTS))
        return [p for p in paths if p.exists()]

    def _ensure_loaded(self) -> None:
        if self._arguments is not None:
            return
        merged: dict[str, dict[str, Any]] = {}
        for path in reversed(self._candidate_paths()):  # bundled 先读，用户层覆盖
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("failed to read argument table %s: %s", path, exc)
                continue
            self._meta = {k: v for k, v in data.items() if k != "arguments"}
            merged.update(data.get("arguments", {}))
        self._arguments = {
            flag: ArgumentInfo(
                flag=flag,
                type=spec.get("type", "str"),
                default=spec.get("default"),
                choices=spec.get("choices"),
                group=spec.get("group", "advanced"),
                priority=int(spec.get("priority", 99)),
                importance=spec.get("importance")
                or importance_of(flag, str(spec.get("group", "advanced"))),
                help=spec.get("help", ""),
                dangerous=bool(spec.get("dangerous", False)),
                requires_restart=bool(spec.get("requires_restart", True)),
                ui=spec.get("ui", _default_ui(spec)),
                flags=spec.get("flags", [flag]),
            )
            for flag, spec in merged.items()
        }
        # 别名索引：主名也放进去，查表只需一个字典。同一别名被两条目声明时
        # 先到先得（同步表按 help 顺序，主名那条更可信）。
        aliases: dict[str, str] = {}
        for flag, info in self._arguments.items():
            for name in [flag, *(info.flags or [])]:
                aliases.setdefault(normalize_flag(str(name)), flag)
        # 官方文档里的简写（``sglang serve --model X --tp 8``）也算认识：Qwen3-Next
        # 那份官方 cookbook 就是这么写的，判它「未知参数」等于说自己导进来的东西
        # 自己不认识。只在规范名确实在表里时才登记，免得凭空造一个参数。
        for short, canonical in _SHORT_FORMS.items():
            if canonical in self._arguments:
                aliases.setdefault(short, canonical)
        # 1.0.1 改名：旧名 → 新名（值语义不变）。同步自老版本时旧名已是主名，
        # setdefault 保留主名登记，不覆盖。
        for old, canonical in _DEPRECATED_FORMS.items():
            if canonical in self._arguments:
                aliases.setdefault(old, canonical)
        self._aliases = aliases
        if not self._arguments:
            logger.warning("argument table empty; custom config degrades to free-form input")

    @property
    def source(self) -> str:
        """表从哪来。**必须自己触发装载**：这些元数据是 :meth:`_ensure_loaded`
        顺带填的，谁先读谁就得负责加载 —— 表头的 ``_table_note`` 就是先读
        ``sglang_version``，不加载的话同步过的表会被报成「随包精简表 / ?」。
        """
        self._ensure_loaded()
        return self._meta.get("source", "bundled")

    @property
    def sglang_version(self) -> str | None:
        self._ensure_loaded()
        return self._meta.get("sglang_version")

    @property
    def generated_at(self) -> str | None:
        self._ensure_loaded()
        return self._meta.get("generated_at")

    def age_days(self) -> int | None:
        """表距今多少天生成；``generated_at`` 缺失或读不出就返回 ``None``。

        返回 ``None`` 时几处界面**一个字都不多说**：在没有时间的表上判「三年没同步」
        是编故事，比不提醒更糟。
        """
        raw = self.generated_at
        if not raw:
            return None
        try:
            stamp = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        except ValueError:
            logger.debug("unparsable generated_at %r", raw)
            return None
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return max(0, (datetime.now(timezone.utc) - stamp).days)

    def is_stale(self, *, days: int = STALE_AFTER_DAYS) -> bool:
        """表是不是老到该提醒去同步了。

        随包精简表**永不判超期**：那种状态是本机没装 sglang，表再怎么新也没用，
        而 ``sgl schema sync`` 在没有可用 binary 时只会失败 —— 提醒一个做不到的动作
        是噪音。「同步来过」的判据与 :func:`sgl_cli.ui.argform._is_baseline` 同源：
        ``source`` 里含 ``sync``。
        """
        if "sync" not in str(self.source).lower():
            return False
        age = self.age_days()
        return age is not None and age >= days

    # ---- 查询 ----

    def resolve_flag(self, flag: str) -> str | None:
        """把用户写的名字（含别名）归一成参数表里的**主名**。不认识给 ``None``。"""
        self._ensure_loaded()
        assert self._arguments is not None
        key = normalize_flag(flag)
        if key in self._arguments:
            return key
        return self._aliases.get(key)

    def get_argument_info(self, flag: str) -> ArgumentInfo | None:
        """按名字查参数。接受 ``tp-size`` / ``tp_size`` / ``--tp-size`` 三种写法，
        也接受官方别名（``--model`` → ``--model-path``、``--ep`` → ``--ep-size``）。"""
        self._ensure_loaded()
        assert self._arguments is not None
        primary = self.resolve_flag(flag)
        return self._arguments.get(primary) if primary else None

    def list_all_arguments(self) -> list[ArgumentInfo]:
        self._ensure_loaded()
        assert self._arguments is not None
        return sorted(
            self._arguments.values(),
            key=lambda a: (importance_rank(a.importance), a.priority, a.flag),
        )

    def get_arguments_by_group(self, group: str) -> list[ArgumentInfo]:
        return [a for a in self.list_all_arguments() if a.group == group]

    def get_groups(self) -> list[str]:
        seen: dict[str, None] = {}
        for arg in self.list_all_arguments():
            seen.setdefault(arg.group, None)
        return list(seen)

    def get_high_priority_arguments(self, limit: int = 25) -> list[ArgumentInfo]:
        return self.list_all_arguments()[:limit]

    def get_critical_arguments(self) -> list[ArgumentInfo]:
        """起服务前最该看的几条（critical + high），参数表单先铺这些。"""
        return [
            info for info in self.list_all_arguments() if info.importance in ("critical", "high")
        ]

    def validate_argument_name(self, flag: str) -> bool:
        return self.get_argument_info(flag) is not None

    def unknown_arguments(self, flags: dict[str, Any]) -> list[str]:
        """返回参数表里不存在的 flag（用于"启动前先告诉我会被拒绝哪些"）。"""
        self._ensure_loaded()
        assert self._arguments is not None
        if not self._arguments:  # 无表时不做门禁，退化为放行
            return []
        return [f for f in flags if not self.validate_argument_name(f)]

    def suggest_flag(self, flag: str) -> str | None:
        """「你是不是想写 ``--tp-size``」。给不出可信候选就返回 ``None``。

        两条来路，都不改变「sglang 才是权威」这件事 —— 这里只是把
        ``unrecognized arguments`` 提前变成一句能照做的提示：

        1. 官方文档/老版本里的简写表（``--tp`` → ``--tp-size``）；
        2. 1.0.1 弃用写法（``--enable-shared-experts-attn-tp`` →
           ``--shared-experts-tp-size``，只建议不自动改写）；
        3. 与参数表（含别名）做编辑距离相似度。
        """
        self._ensure_loaded()
        assert self._arguments is not None
        key = normalize_flag(flag)
        guess = _DEPRECATED_SUGGEST.get(key)
        if guess and guess in self._arguments:
            return guess
        guess = _SHORT_FORMS.get(key)
        if guess:
            primary = self._aliases.get(guess)
            if primary or guess in self._arguments:
                return primary or guess
        close = difflib.get_close_matches(key, list(self._aliases), n=1, cutoff=0.74)
        if not close:
            return None
        return self._aliases.get(close[0], close[0])

    def categories(self) -> dict[str, dict[str, Any]]:
        if self._categories is None:
            path = _bundled_path(BUNDLED_CATEGORIES)
            loaded: dict[str, dict[str, Any]] = {}
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                loaded = {}
            self._categories = loaded if isinstance(loaded, dict) else {}
        return self._categories

    def category_meta(self, group: str) -> dict[str, Any]:
        return self.categories().get(group, {"label": group})

    def build_cli_args(self, values: dict[str, Any]) -> list[str]:
        """把 ``{flag: value}`` 编译成 argv 片段（未知 flag 原样保留并告警）。"""
        argv: list[str] = []
        for flag, value in values.items():
            name = normalize_flag(flag)
            info = self.get_argument_info(name)
            if info is None:
                logger.warning("unknown argument %s passed through unvalidated", flag)
                argv.extend(_naive_cli(name, value))
                continue
            argv.extend(info.cli_value(value))
        return argv


def _default_ui(spec: dict[str, Any]) -> str:
    if spec.get("choices"):
        return "select"
    arg_type = spec.get("type", "str")
    if arg_type == "bool":
        return "toggle"
    if arg_type in ("int", "integer", "float", "double"):
        return "number"
    if arg_type in ("str", "string") and len(str(spec.get("default", ""))) > 60:
        return "textarea"
    return "input"


def _naive_cli(flag: str, value: Any) -> list[str]:
    if isinstance(value, bool):
        return [flag] if value else []
    if isinstance(value, (list, tuple)):
        return [flag, *[str(v) for v in value]] if value else []
    if value is None:
        return []
    return [flag, str(value)]


@lru_cache(maxsize=1)
def _bundled_path(filename: str) -> Path:
    """定位随包发布的 JSON（兼容 zipimport / 源码树两种形态）。"""
    try:
        ref = resources.files("sgl_cli.config").joinpath("data", filename)
        return Path(str(ref))
    except (FileNotFoundError, ModuleNotFoundError, OSError):  # pragma: no cover
        return Path(__file__).parent / "data" / filename


def get_schema_manager() -> SchemaManager:
    """当前配置目录的参数表。

    这里曾经挂 ``@lru_cache(maxsize=1)`` 做「进程级单例（避免反复读 JSON）」——
    但表是按配置目录存的，进程级缓存等于让第一个问它的人定调：
    ``sgl --config-dir B`` 会拿 A 目录（甚至 ``~/.config/sgl-cli``）同步出的大表
    判「这参数不存在」而拦下启动；同一进程里跑完一条命令再跑第二条，表还不跟着
    ``--config-dir`` 走。memo 挖到 :attr:`ConfigManager.schema_manager`（跟目录走，
    同样只读一次 JSON），同步完用 :meth:`ConfigManager.invalidate_schema_cache` 作废。
    """
    from .manager import get_config

    return get_config().schema_manager
