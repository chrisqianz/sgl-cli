"""``sgl import``：把 **sglang 官方启动配方**导成本地档位。

这是本项目的主路径：官方文档里那条 ``python -m sglang.launch_server …``（包括
MoE 专家换页那套 ``--enable-paged-experts`` 参数）一键变成 ``profiles.json`` 里的
一个配置文件，之后选中它启动即可 —— 用户不需要记住任何参数，也不需要往命令行
后面堆参数。

三种来源：

- ``sgl import recipes`` / ``sgl import recipe Qwen/Qwen3-Next`` —— 官方 cookbook
- ``sgl import recipe feature/paged-experts`` —— 官方特性文档里的示例命令
- ``sgl import command "…"`` / ``sgl import file 某文档.md`` —— 离线粘贴或本地文件
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ...config import get_config
from ...config.profiles import Profile
from ...config.recipes import (
    Recipe,
    RecipeError,
    RecipesFetcher,
    available_name,
    profile_from_command,
    profiles_from_markdown,
)
from ...config.schemas import get_schema_manager
from ...errors import SglCliError
from ...i18n import t
from ..output import emit, fail, info, kv, plain, success, table, warn


def cmd_import(args: argparse.Namespace) -> int:
    kind = getattr(args, "kind", None)
    handlers = {
        "recipes": _list_recipes,
        "recipe": _import_recipe,
        "command": _import_command,
        "file": _import_file,
    }
    handler = handlers.get(str(kind))
    if handler is None:
        fail(t("cli.unknown_action", command="import", action=str(kind)))
        return 2
    return handler(args)


# ----------------------------------------------------------------------- recipes


def _fetcher() -> RecipesFetcher:
    """带离线缓存的取文档客户端（缓存落在配置目录，跟档位一起走）。"""
    config = get_config()
    return RecipesFetcher(cache_path=config.config_dir / "recipes_cache.json")


def _list_recipes(args: argparse.Namespace) -> int:
    try:
        recipes = _fetcher().list_recipes(vendor=getattr(args, "vendor", None))
    except SglCliError as exc:
        return _report_error(exc)
    emit(
        {"recipes": [asdict(recipe) for recipe in recipes]},
        render=lambda: _render_recipes(recipes, vendor=getattr(args, "vendor", None)),
    )
    return 0


def _render_recipes(recipes: list[Recipe], *, vendor: str | None) -> None:
    if not recipes:
        info(t("import.no_recipes"))
        return
    rows = [
        (
            recipe.id,
            recipe.kind,
            str(len(recipe.commands)) if recipe.commands else "-",
            recipe.title or recipe.source_path.rsplit("/", 1)[-1],
        )
        for recipe in recipes
    ]
    table(t("import.list_title", vendor=vendor or "*"), ["id", "kind", "cmds", "title"], rows)
    if any(recipe.kind == "vendor" for recipe in recipes):
        info(t("import.vendor_hint"))
    else:
        info(t("import.list_hint"))


def _import_recipe(args: argparse.Namespace) -> int:
    recipe_id = getattr(args, "id", None)
    if not recipe_id:
        fail(t("import.need_id"))
        return 2
    try:
        recipe = _fetcher().fetch(recipe_id)
        if recipe.cells:
            profiles, note = _profiles_from_cells(recipe, args)
        else:
            profiles = [
                profile_from_command(
                    command,
                    name=args.name if len(recipe.commands) == 1 else None,
                    model=getattr(args, "model", None),
                    source=recipe.source_path,
                    # 官方配方有稳定身份：重导同一份文档时 _persist 会就地更新那条
                    # 档位，而不是每次都多存一份 official_…_v2 / _v3。
                    recipe=f"{recipe.id}#{index}",
                )
                for index, command in enumerate(recipe.commands)
            ]
            note = ""
    except SglCliError as exc:
        return _report_error(exc)
    if not profiles:
        fail(t("import.no_command", source=recipe.source_path))
        return 1
    info(t("import.fetched", id=recipe.id, count=len(profiles)))
    if note:
        info(note)
    return _persist(profiles, args)


def _profiles_from_cells(recipe: Recipe, args: argparse.Namespace) -> tuple[list[Profile], str]:
    """Deploy 面板那种文档：几十格里先按本机硬件挑，再一格一条档位。

    为什么不一次全导：官方一份表常有 60+ 格（硬件 × 精度 × 策略），全塞进档位列表
    就等于把「不用记参数」变成「在一排 official_ 里自己挑」。挑不到本机卡时退回
    官方验证过的格子，并说清是按什么挑的。
    """
    from ...config.recipes import distinguish_names, select_cells
    from ...config.recommend import detect_gpu_names

    names = detect_gpu_names()
    selected, basis = select_cells(recipe.cells, device_names=names)
    profiles = [
        profile_from_command(
            cell.command,
            name=args.name if len(selected) == 1 else None,
            model=getattr(args, "model", None),
            source=recipe.source_path,
            description=_cell_note(recipe, cell),
            # 身份用维度而不是下标：换台机器匹配到的格子不同，下标会把用户档位改错。
            recipe=f"{recipe.id}#{cell.identity()}",
        )
        for cell in selected
    ]
    # 同一份权重的好几格只差策略，档位名会撞：撞了就是后一条悄悄盖掉前一条。
    distinguish_names(selected, profiles)
    if basis == "gpu":
        note = t("import.cells_gpu", gpus=", ".join(names[:2]) or "?", count=len(profiles))
    elif basis == "verified":
        note = t("import.cells_verified", count=len(profiles))
    else:
        note = t("import.cells_all", count=len(profiles))
    return profiles, note


def _cell_note(recipe: Recipe, cell: Any) -> str:
    """档位说明：来自哪份文档、哪一格、官方验没验证、有没有注意事项。"""
    parts = [
        f"imported from {recipe.source_path}",
        cell.label(),
        t("import.cell_verified" if cell.verified else "import.cell_unverified"),
    ]
    if cell.warn:
        parts.append(cell.warn[:90].rstrip() + ("…" if len(cell.warn) > 90 else ""))
    return " · ".join(part for part in parts if part)


# ------------------------------------------------------------- 粘贴命令 / 本地文件


def _import_command(args: argparse.Namespace) -> int:
    text = getattr(args, "text", None)
    if not text or text == "-":
        text = sys.stdin.read() if not sys.stdin.isatty() else ""
    if not text.strip():
        fail(t("import.need_command"))
        return 2
    try:
        profile = profile_from_command(
            text,
            name=getattr(args, "name", None),
            model=getattr(args, "model", None),
            source="command",
        )
    except SglCliError as exc:
        return _report_error(exc)
    return _persist([profile], args)


def _import_file(args: argparse.Namespace) -> int:
    path = Path(getattr(args, "path", None) or "")
    if not path.exists():
        fail(t("import.file_missing", path=str(path)))
        return 1
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        if path.suffix.lower() == ".json":
            profiles = _profiles_from_json(text, name=getattr(args, "name", None))
        else:
            profiles = profiles_from_markdown(
                text,
                source=str(path),
                model=getattr(args, "model", None),
                # 同一份本地文档重导也走就地更新：身份 = 文件路径 + 第几条命令
                recipe_prefix=str(path),
            )
    except SglCliError as exc:
        return _report_error(exc)
    if not profiles:
        fail(t("import.no_command", source=str(path)))
        return 1
    return _persist(profiles, args)


def _profiles_from_json(text: str, *, name: str | None) -> list[Profile]:
    """一个 .json 可以是单条档位，也可以是档位列表（批量导出）。"""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RecipeError(
            f"not valid JSON: {exc}", hint="expect a profile object or a list"
        ) from exc
    items = data if isinstance(data, list) else [data]
    profiles = [Profile.from_dict(dict(item)) for item in items if isinstance(item, dict)]
    if name and len(profiles) == 1:
        profiles[0].name = name
    return profiles


# --------------------------------------------------------------------- 落盘


def _persist(profiles: list[Profile], args: argparse.Namespace) -> int:
    config = get_config()
    force = bool(getattr(args, "force", False))
    dry_run = bool(getattr(args, "dry_run", False))
    taken = [profile.name for profile in config.list_profiles()]
    saved: list[dict[str, Any]] = []

    for profile in profiles:
        # 有配方身份（官方文档 / 本地文件）且已导入过 → 沿用原名就地更新。
        # 少了这一步，官方文档每重导一次就多一排 official_…_v2/_v3，
        # 用户面对的是一堆几乎同名的档位，等于没有「一键拿官方配置」这条路。
        previous = None if force else config.profile_store.by_recipe(profile.recipe)
        if previous is not None:
            name = previous.name
            # 身份沿用，时间戳跟着走；创建时间属于第一次导入，不该被刷新
            profile.created_at = previous.created_at
        else:
            name = profile.name if force else available_name(taken, profile.name)
        renamed = name != profile.name
        profile.name = name
        # 同一批里也要防重名：``taken`` 只在开头取过一次快照，不补进去的话
        # 「一批里两条同名」会变成后一条静默盖掉前一条（Deploy 面板几格同权重就是这种）。
        taken.append(name)
        unknown = _unknown_arguments(profile)
        saved.append(
            {
                "profile": profile.to_dict(),
                "renamed": renamed,
                "updated": previous is not None,
                "unknown": unknown,
            }
        )
        if dry_run:
            continue
        config.save_profile(profile)
        if previous is None:
            taken.append(name)

    emit(
        {"saved": saved, "dry_run": dry_run},
        render=lambda: _render_saved(saved, dry_run=dry_run),
    )
    return 0


def _render_saved(saved: list[dict[str, Any]], *, dry_run: bool) -> None:
    for item in saved:
        profile = item["profile"]
        if dry_run:
            plain(f"[bold]{t('import.dry_run', name=profile['name'])}[/bold]")
        elif item.get("updated"):
            success(t("import.updated", name=profile["name"], model=profile["model_path"]))
        else:
            success(t("import.saved", name=profile["name"], model=profile["model_path"]))
        kv(
            profile["name"],
            [(f"{flag}", str(value)) for flag, value in sorted(profile["arguments"].items())]
            + [(f"env {k}", str(v)) for k, v in sorted((profile.get("environment") or {}).items())],
        )
        if item["renamed"]:
            info(t("import.renamed", name=profile["name"]))
        for flag in item["unknown"]:
            warn(t("import.unknown_flag", flag=flag, version=_schema_version()))
            guess = _guess_flag(flag)
            if guess:
                info(t("import.unknown_flag_guess", guess=guess))
        if not dry_run:
            info(t("import.next_hint", name=profile["name"]))


def _unknown_arguments(profile: Profile) -> list[str]:
    """参数表只是提个醒，它自己坏了不能把导入弄失败（导入是主路径）。"""
    try:
        return list(get_schema_manager().unknown_arguments(profile.arguments))
    except Exception:  # noqa: BLE001 —— 降级成“没信息”，不是报错
        return []


def _guess_flag(flag: str) -> str | None:
    """官方文档里的写法与参数表差一个字时，给一个能照抄的候选。"""
    try:
        return get_schema_manager().suggest_flag(flag)
    except Exception:  # noqa: BLE001 —— 同上，提示功能不参与成败
        return None


def _schema_version() -> str:
    try:
        return str(get_schema_manager().sglang_version or "?")
    except Exception:  # 参数表没加载成功时别把导入也弄失败
        return "?"


def _report_error(exc: SglCliError) -> int:
    fail(t("import.failed", error=exc.message))
    if exc.hint:
        info(exc.hint)
    return 1
