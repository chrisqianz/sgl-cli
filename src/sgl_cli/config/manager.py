"""配置管理：目录解析、YAML 读写、UI 偏好、默认参数、最近使用。

目录策略与 vllm-cli 一致但更严格：
1. ``SGL_CLI_CONFIG_DIR`` 显式指定（CI / 多实例隔离）
2. 否则 ``~/.config/sgl-cli``
3. 整棵子树落在 Windows 盘符根（``C:\\``）→ 忽略并告警，回退默认
   （vllm-cli 曾因此把配置写到盘符根，见 ADR-6）
"""

from __future__ import annotations

import copy
import json
import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:  # 只在类型检查时需要，运行时要局部导入避开循环
    from .schemas import SchemaManager

from .profiles import ProfileStore, load_builtin_profiles
from .sync import sync_arguments

logger = logging.getLogger(__name__)

APP_DIR_NAME = "sgl-cli"
ENV_CONFIG_DIR = "SGL_CLI_CONFIG_DIR"

CONFIG_FILE = "config.yaml"
PROFILES_FILE = "profiles.json"
BUILTIN_PROFILES_FILE = "builtin_profiles.json"
ARGUMENTS_FILE = "sglang_arguments.json"
OVERRIDES_FILE = "argument_overrides.json"
RECENT_MODELS_FILE = "recent_models.json"
USAGE_HISTORY_FILE = "usage_history.json"
LOGS_DIR = "logs"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 30000


class ConfigManager:
    """单例式配置管理器（进程内通过 :func:`get_config` 获取）。"""

    def __init__(self, config_dir: Path | None = None) -> None:
        self.config_dir = config_dir or _resolve_config_dir()
        self._data: dict[str, Any] | None = None
        # 用户真正写过的键（合并默认值**之前**的快照）。``get()`` 分不出
        # “没配过”和“配成了默认值”，binary 自动发现需要这个区分。
        self._authored: dict[str, Any] = {}
        self.profile_store = ProfileStore(self.config_dir / PROFILES_FILE)
        # 参数表跟着配置目录存，所以缓存也放在实例上（见 :attr:`schema_manager`）。
        self._schema: Any | None = None

    # ---- 路径 ----

    @property
    def config_file(self) -> Path:
        return self.config_dir / CONFIG_FILE

    @property
    def arguments_file(self) -> Path:
        """用户级同步产物；不存在时 SchemaManager 会用 bundled。"""
        return self.config_dir / ARGUMENTS_FILE

    @property
    def overrides_file(self) -> Path:
        return self.config_dir / OVERRIDES_FILE

    @property
    def recent_models_file(self) -> Path:
        return self.config_dir / RECENT_MODELS_FILE

    @property
    def usage_history_file(self) -> Path:
        """「这台机器上哪组参数真跑起来过」。与档位分开存：档位是意图，历史是事实。"""
        return self.config_dir / USAGE_HISTORY_FILE

    @property
    def logs_dir(self) -> Path:
        return self.config_dir / LOGS_DIR

    @property
    def builtin_profiles_path(self) -> Path:
        from .schemas import _bundled_path  # 局部导入避免循环

        return _bundled_path(BUILTIN_PROFILES_FILE)

    @property
    def schema_manager(self) -> SchemaManager:
        """本配置目录的参数表（实例内 memo，不跨目录共享）。

        为什么不能是进程级单例：表是按配置目录存的（``<config-dir>/sglang_arguments.json``）。
        以前 ``get_schema_manager()`` 挂 ``@lru_cache(maxsize=1)``，等于让进程里第一个
        问它的人定调 —— ``sgl --config-dir B serve …`` 会拿 A 目录（甚至
        ``~/.config/sgl-cli``）同步出来的 565 条大表去判「这参数不存在」，直接拦下启动；
        测试里则变成「跟跑在它前面那个测试」相关的飘红。
        """
        if self._schema is None:
            from .schemas import SchemaManager  # 局部导入避免循环

            self._schema = SchemaManager(config_dir=self.config_dir)
        return self._schema

    def invalidate_schema_cache(self) -> None:
        """参数表被重写过（:meth:`sync_now` 写完文件）之后调这个，不然读的还是旧表。"""
        self._schema = None

    def ensure_dirs(self) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    # ---- YAML ----

    def load(self, *, reload: bool = False) -> dict[str, Any]:
        if self._data is not None and not reload:
            return self._data
        data: dict[str, Any] = {}
        if self.config_file.exists():
            try:
                loaded = yaml.safe_load(self.config_file.read_text(encoding="utf-8"))
                data = loaded if isinstance(loaded, dict) else {}
            except (OSError, yaml.YAMLError) as exc:
                logger.error("config.yaml unreadable, using defaults: %s", exc)
                data = {}
        self._authored = copy.deepcopy(data)
        self._data = _merge_defaults(data)
        return self._data

    def save(self) -> None:
        self.ensure_dirs()
        self.load()
        # 只写用户真写过的键：把 _merge_defaults 的默认值一起落盘，会让
        # ``authored("sglang.binary")`` 从此永远非空，自动发现/默认值升级全失效。
        data = self._authored
        tmp = self.config_file.with_suffix(".yaml.tmp")
        tmp.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        tmp.replace(self.config_file)

    def get(self, path: str, default: Any = None) -> Any:
        """点路径读取：``get("ui.dashboard.layout", "ops")``。"""
        node: Any = self.load()
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def authored(self, path: str) -> Any:
        """点路径读用户**真写过**的值；只来自默认值的键返回 ``None``。

        ``_merge_defaults`` 会把 ``sglang.binary`` 这类默认值填进内存，于是
        “没配过”在 ``get()`` 眼里长得和“配成了 ``sglang``”一样 —— binary
        自动发现靠 ``get()`` 就永远轮不到。``unset`` 写 ``None`` 也算“没配过”。

        必须先 :meth:`load`：``_authored`` 是装载文件时才填的，新构造的实例
        还没读过盘，直接查会一律返回 ``None`` —— 用户明明 ``config set`` 过的
        binary 就被当成“没配过”，自动发现把他配的路径盖掉。
        """
        self.load()
        node: Any = self._authored
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return None
            node = node[part]
        return node

    def set(self, path: str, value: Any) -> None:
        parts = path.split(".")
        node = self.load()
        for part in parts[:-1]:
            nxt = node.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                node[part] = nxt
            node = nxt
        node[parts[-1]] = value
        # 同步记一笔“用户配过了”，否则同一进程里刚 set 完菜单还显「自动发现」
        authored_node = self._authored
        for part in parts[:-1]:
            nxt = authored_node.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                authored_node[part] = nxt
            authored_node = nxt
        authored_node[parts[-1]] = value
        self.save()

    # ---- 语义化访问 ----

    def get_sglang_binary(self) -> str:
        """返回用来启动服务的 sglang 可执行文件。

        优先级：显式配置（``sgl config set sglang.binary …``）> 自动发现 > 兵底。
        自动发现先查当前解释器（含 sgl-cli 自己的 venv）同目录，再查 PATH
        —— 在那里 ``pip install sglang`` 就直接能跑，不必先让用户手填路径。
        用户显式置空（``sgl config set sglang.binary ""``）就返回空串 ——
        否则 ``build_plan`` 里“没配置 binary”那条带 ``sgl system doctor``
        建议的分支永远跑不到。
        """
        raw = self.authored("sglang.binary")
        if raw is None:
            from ..system.discovery import find_sglang

            return find_sglang() or "sglang"
        return str(raw).strip()

    def sglang_binary_is_auto(self) -> bool:
        """当前 binary 是不是自动发现来的（菜单里拿来标「自动发现」/「已手动设置」）。"""
        if self.authored("sglang.binary") is not None:
            return False
        from ..system.discovery import find_sglang

        return find_sglang() is not None

    def get_server_defaults(self) -> dict[str, Any]:
        raw = self.get("server.defaults", {}) or {}
        defaults = dict(raw) if isinstance(raw, dict) else {}
        defaults.setdefault("host", DEFAULT_HOST)
        defaults.setdefault("port", DEFAULT_PORT)
        return defaults

    def get_auto_metrics(self) -> bool:
        """是否自动注入 ``--enable-metrics``（默认开，UI 会显示实际状态）。"""
        return bool(self.get("server.auto_enable_metrics", True))

    def get_ui_preferences(self) -> dict[str, Any]:
        prefs = dict(self.get("ui", {}) or {})
        dashboard = dict(prefs.get("dashboard", {}) or {})
        dashboard.setdefault("layout", "ops")
        dashboard.setdefault("refresh_ms", 1000)
        dashboard.setdefault("show_gpu", True)
        dashboard.setdefault("log_maxlen", 2000)
        dashboard.setdefault("history_length", 600)
        dashboard.setdefault("show_hidden_panes", False)
        dashboard.setdefault("panes", {})
        prefs["dashboard"] = dashboard
        prefs.setdefault("language", "auto")
        prefs.setdefault("confirm_delete", True)
        return prefs

    def set_language(self, language: str) -> None:
        self.set("ui.language", language)

    def get_language(self) -> str:
        return str(self.get("ui.language", "auto") or "auto")

    # ---- 档位 ----

    def builtin_profiles(self):
        return load_builtin_profiles(self.builtin_profiles_path)

    def list_profiles(self):
        return self.profile_store.all(self.builtin_profiles())

    def get_profile(self, name: str):
        return self.profile_store.get(name, self.builtin_profiles())

    def save_profile(self, profile) -> None:
        self.profile_store.save(profile)

    def delete_profile(self, name: str) -> bool:
        return self.profile_store.delete(name)

    def export_profile(self, name: str, dest: Path) -> bool:
        profile = self.get_profile(name)
        if profile is None:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            json.dumps(profile.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return True

    def import_profile(self, source: Path, *, rename: str | None = None) -> bool:
        if not source.exists():
            return False
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.error("profile import failed: %s", exc)
            return False
        from .profiles import Profile

        profile = Profile.from_dict(data)
        profile.name = rename or profile.name
        profile.builtin = False
        self.profile_store.save(profile)
        return True

    # ---- 参数表 ----

    def sync_now(self, *, sglang: str | None = None):
        """从本机 sglang 同步参数表（幂等；失败时保留旧表）。"""
        overrides = self._load_overrides()
        return sync_arguments(
            self.arguments_file,
            sglang=sglang or self.get_sglang_binary(),
            user_overrides=overrides,
        )

    def _load_overrides(self) -> dict[str, Any]:
        if not self.overrides_file.exists():
            return {}
        try:
            data = json.loads(self.overrides_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return dict(data.get("overrides", {})) if isinstance(data, dict) else {}

    def argument_overrides(self) -> dict[str, Any]:
        return self._load_overrides()


# ---------------------------------------------------------------- helpers


def _resolve_config_dir() -> Path:
    env = os.environ.get(ENV_CONFIG_DIR)
    if env:
        path = Path(env).expanduser()
        if _is_drive_root(path):
            logger.warning(
                "%s points at a drive root (%s); falling back to default", ENV_CONFIG_DIR, path
            )
        else:
            return path
    if sys.platform == "win32":  # pragma: no cover - Windows
        base = os.environ.get("APPDATA") or str(Path.home())
        path = Path(base) / APP_DIR_NAME
        if _is_drive_root(path):
            logger.warning("APPDATA resolves to a drive root; using ~/.config instead")
            return Path.home() / ".config" / APP_DIR_NAME
        return path
    return Path.home() / ".config" / APP_DIR_NAME


def _is_drive_root(path: Path) -> bool:
    """``C:\\`` / ``/`` 这类盘符根或文件系统根。"""
    try:
        resolved = Path(os.path.abspath(str(path)))
    except (OSError, ValueError):
        return True
    if str(resolved) in ("/", "\\", ""):
        return True
    parents = list(resolved.parents)
    # Windows: C: 的 parents == [C:\\]，且 parent == self
    return len(parents) <= 1 and str(resolved) == str(parents[0] if parents else resolved)


def _merge_defaults(data: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {
        "version": 1,
        "sglang": {"binary": "sglang"},
        "server": {
            "defaults": {"host": DEFAULT_HOST, "port": DEFAULT_PORT},
            "auto_enable_metrics": True,
        },
        "ui": {
            "language": "auto",
            "confirm_delete": True,
            "dashboard": {
                "layout": "ops",
                "refresh_ms": 1000,
                "show_gpu": True,
                "log_maxlen": 2000,
                "history_length": 600,
                "show_hidden_panes": False,
                "panes": {},
            },
        },
    }
    _deep_update(merged, data)
    return merged


def _deep_update(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _deep_update(dst[key], value)
        elif value is not None:
            dst[key] = value


_config: ConfigManager | None = None


def get_config() -> ConfigManager:
    global _config
    if _config is None:
        _config = ConfigManager()
    return _config


def set_config(config: ConfigManager) -> None:
    """注入配置单例（``--config-dir`` 与测试用）。"""
    global _config
    _config = config


def reset_config_singleton() -> None:
    """测试钩子：换配置目录时重建单例。"""
    global _config
    _config = None
