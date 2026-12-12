"""启动档位（profile）：一组带元数据的 ``sglang serve`` 参数。"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MAX_RECENT = 10


@dataclass(slots=True)
class Profile:
    """一个可复用的启动配置。"""

    name: str
    model_path: str
    arguments: dict[str, Any] = field(default_factory=dict)
    #: 启动子进程的环境变量。官方 MoE 卸载示例里带 ``SGLANG_OPT_FP8_WO_A_GEMM=1``
    #: 这类前缀，只抄参数会丢掉决定成败的开关，所以官方配方导入必须连它一起存。
    environment: dict[str, str] = field(default_factory=dict)
    description: str = ""
    #: 官方配方身份（``Qwen/Qwen3-Next#0``：配方 id + 文档里的第几条命令）。
    #: 重新导入同一份配方时靠它**就地更新**，而不是每次都多存一份 ``_v2``/``_v3``；
    #: 它同时是「这个档位从哪来」的出处，手建 / 粘贴命令的档位是空串。
    recipe: str = ""
    builtin: bool = False
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    last_used_at: float | None = None
    use_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model_path": self.model_path,
            "arguments": self.arguments,
            "environment": self.environment,
            "description": self.description,
            "recipe": self.recipe,
            "builtin": self.builtin,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_used_at": self.last_used_at,
            "use_count": self.use_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Profile:
        return cls(
            name=str(data.get("name", "unnamed")),
            model_path=str(data.get("model_path", "")),
            arguments=dict(data.get("arguments", {}) or {}),
            environment={str(k): str(v) for k, v in (data.get("environment", {}) or {}).items()},
            description=str(data.get("description", "")),
            recipe=str(data.get("recipe", "") or ""),
            builtin=bool(data.get("builtin", False)),
            created_at=float(data.get("created_at", time.time())),
            updated_at=float(data.get("updated_at", time.time())),
            last_used_at=data.get("last_used_at"),
            use_count=int(data.get("use_count", 0) or 0),
        )

    def merged_with(self, extra: dict[str, Any] | None) -> dict[str, Any]:
        """档位参数 + 临时覆盖（临时覆盖优先）。"""
        merged = dict(self.arguments)
        if extra:
            merged.update(extra)
        return merged


class ProfileStore:
    """``~/.config/sgl-cli/profiles.json`` 的读写。

    内置档位不落盘（来自 ``data/builtin_profiles.json``），只在列表里合并展示，
    避免用户改坏内置项后无法恢复。
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._cache: dict[str, Profile] | None = None

    # ---- 读 ----

    def all(self, builtin: list[Profile] | None = None) -> list[Profile]:
        profiles = list(self._load().values())
        for item in builtin or []:
            if item.name not in self._load():
                profiles.append(item)
        # 内置档位是模板，固定在前；用户档位按最近使用排，刚跑过的先出现。
        return sorted(
            profiles,
            key=lambda p: (not p.builtin, -(p.last_used_at or 0), p.name.lower()),
        )

    def get(self, name: str, builtin: list[Profile] | None = None) -> Profile | None:
        for profile in self.all(builtin):
            if profile.name == name:
                return profile
        return None

    def names(self) -> list[str]:
        return list(self._load().keys())

    def _load(self) -> dict[str, Profile]:
        if self._cache is not None:
            return self._cache
        store: dict[str, Profile] = {}
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.error("profiles.json unreadable, treating as empty: %s", exc)
                data = {}
            for item in data.get("profiles", []):
                profile = Profile.from_dict(item)
                store[profile.name] = profile
        self._cache = store
        return store

    # ---- 写 ----

    def save(self, profile: Profile) -> Profile:
        profile.updated_at = time.time()
        store = self._load()
        if profile.name in store and store[profile.name].builtin:
            profile.builtin = False  # 同名内置档位被用户改写 → 变成用户档位
        profile.builtin = False
        store[profile.name] = profile
        self._flush(store)
        return profile

    def delete(self, name: str) -> bool:
        store = self._load()
        if name not in store:
            return False
        del store[name]
        self._flush(store)
        return True

    def mark_used(self, name: str) -> None:
        store = self._load()
        profile = store.get(name)
        if profile is None:
            return
        profile.last_used_at = time.time()
        profile.use_count += 1
        self._flush(store)

    def by_recipe(self, recipe: str, builtin: list[Profile] | None = None) -> Profile | None:
        """按官方配方身份找已导入的档位（``Qwen/Qwen3-Next#0``）。

        重新导入同一份官方配方时用它**就地更新**：官方文档改了参数，用户重导一次
        就该刷新，而不是在 ``profiles.json`` 里堆一排 ``official_…_v12``。
        """
        if not recipe:
            return None
        for profile in self.all(builtin):
            if getattr(profile, "recipe", "") == recipe:
                return profile
        return None

    def recent(self, builtin: list[Profile] | None = None, limit: int = 5) -> list[Profile]:
        used = [p for p in self.all(builtin) if p.last_used_at]
        return sorted(used, key=lambda p: p.last_used_at or 0, reverse=True)[:limit]

    def _flush(self, store: dict[str, Profile]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "profiles": [p.to_dict() for p in store.values()]}
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)
        self._cache = store

    def invalidate(self) -> None:
        self._cache = None


def load_builtin_profiles(path: Path) -> list[Profile]:
    """读取随包内置档位；文件缺失/损坏时返回空列表而不是崩溃。"""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("builtin profiles unreadable: %s", exc)
        return []
    return [Profile.from_dict({**item, "builtin": True}) for item in data.get("profiles", [])]


def recent_models(path: Path) -> list[str]:
    """读取最近使用模型列表（缺文件返回空）。"""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [str(m) for m in data.get("models", [])][:MAX_RECENT]


def add_recent_model(path: Path, model_path: str) -> None:
    """把模型加入最近使用列表（去重、限长）。"""
    items = [m for m in recent_models(path) if m != model_path]
    items.insert(0, model_path)
    items = items[:MAX_RECENT]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({"version": 1, "models": items}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    tmp.replace(path)


# ------------------------------------------------------------------ 使用历史
#
# ``recent_models`` 记的是「用过哪个模型」，这里记的是「**这台机器上**这个模型
# 用这组参数有没有真跑起来」。L4 的价值全在这条：换机器 / 换卡数以后，档位里
# 存的参数未必还成立，而「上次在这台机器上就这么起来的」是最有用的先验。


#: 一次启动的完整档案（模型 + 参数 + 结果）。失败记录也留着 —— 那是排障线索。
MAX_HISTORY = 60


def read_runs(path: Path) -> list[dict[str, Any]]:
    """读使用历史，**新的在前**。坏文件当空，不抛。"""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    runs = data.get("runs", []) if isinstance(data, dict) else []
    return [run for run in runs if isinstance(run, dict)]


def record_run(
    path: Path,
    *,
    model: str,
    profile: str | None = None,
    arguments: dict[str, Any] | None = None,
    ok: bool = True,
) -> None:
    """记一次启动（成功或失败）。

    同一档位 + 同一模型的旧**成功**记录会被新的那条顶掉，只留最近一次；
    失败记录不合并 —— 「上次也是这么死的」值得留下来。
    """
    entry: dict[str, Any] = {
        "at": time.time(),
        "model": str(model),
        "profile": str(profile) if profile else None,
        "arguments": dict(arguments or {}),
        "ok": bool(ok),
    }
    runs = [
        run
        for run in read_runs(path)
        if not (
            ok
            and run.get("ok")
            and run.get("model") == entry["model"]
            and run.get("profile") == entry["profile"]
        )
    ]
    runs.insert(0, entry)
    runs = runs[:MAX_HISTORY]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({"version": 1, "runs": runs}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    tmp.replace(path)


def last_successful_run(
    path: Path, *, model: str | None = None, profile: str | None = None
) -> dict[str, Any] | None:
    """最近一次真起来的组合（按模型或档位过滤）。找不到给 ``None``。"""
    for run in read_runs(path):
        if not run.get("ok"):
            continue
        if model is not None and run.get("model") != model:
            continue
        if profile is not None and run.get("profile") != profile:
            continue
        return run
    return None
