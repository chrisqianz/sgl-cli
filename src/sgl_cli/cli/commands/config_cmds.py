"""配置类子命令：config / profile / model / schema。"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from ...config import get_config
from ...config.profiles import Profile
from ...config.schemas import get_schema_manager, normalize_flag
from ...config.sync import SyncResult
from ...i18n import t
from ..output import emit, fail, info, kv, parse_assignments, plain, success, table, warn

# ----------------------------------------------------------------------- config


def cmd_config(args: argparse.Namespace) -> int:
    config = get_config()
    action = args.action or "show"

    if action == "path":
        emit(
            {"config_dir": str(config.config_file.parent)},
            render=lambda: plain(str(config.config_file.parent)),
        )
        return 0
    if action == "show":
        if args.key:
            value = config.get(args.key)
            emit({args.key: value}, render=lambda: plain(f"{args.key} = {value}"))
            return 0
        data = config.load()
        emit(data, render=lambda: _render_config(data))
        return 0
    if action == "set":
        if not args.key or args.value is None:
            fail(t("config.need_key_value"))
            return 2
        from ..output import coerce

        config.set(args.key, coerce(args.value))
        config.save()
        emit(
            {"set": args.key, "value": config.get(args.key)},
            render=lambda: success(t("config.set_done", name=args.key)),
        )
        return 0
    if action == "unset":
        if not args.key:
            fail(t("config.need_key"))
            return 2
        config.set(args.key, None)
        config.save()
        emit({"unset": args.key}, render=lambda: success(t("config.unset_done", name=args.key)))
        return 0
    if action == "reset":
        if config.config_file.exists():
            backup = config.config_file.with_suffix(".yaml.bak")
            shutil.copy2(config.config_file, backup)
            config.config_file.unlink()
        config.load(reload=True)
        emit({"reset": True}, render=lambda: success(t("config.reset_done")))
        return 0
    fail(t("cli.unknown_action", command="config", action=action))
    return 2


def _render_config(data: dict[str, Any]) -> None:
    rows: list[tuple[str, Any]] = []

    def walk(node: Any, prefix: str = "") -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, f"{prefix}{key}.")
        else:
            rows.append((prefix.rstrip("."), node))

    walk(data)
    table(t("config.title"), ["key", "value"], rows, styles=["bold", ""])


# ---------------------------------------------------------------------- profile


def cmd_profile(args: argparse.Namespace) -> int:
    config = get_config()
    action = args.action or "list"

    if action == "list":
        profiles = config.list_profiles()
        emit(
            {"profiles": [p.to_dict() for p in profiles]},
            render=lambda: _render_profiles(profiles),
        )
        return 0

    if action == "show":
        profile = config.get_profile(args.name or "")
        if profile is None:
            fail(t("profile.not_found", name=args.name))
            return 1
        emit(
            profile.to_dict(),
            render=lambda: kv(f"profile · {profile.name}", _profile_rows(profile)),
        )
        return 0

    if action == "create":
        if not args.name:
            fail(t("profile.need_name"))
            return 2
        model = getattr(args, "model", None)
        if not model:
            fail(t("profile.need_model"))
            return 2
        profile = Profile(
            name=args.name,
            model_path=model,
            arguments=parse_assignments(args.overrides or [], source="--set"),
            environment=_parse_env(getattr(args, "env", None) or []),
            description=getattr(args, "description", None) or "",
        )
        config.save_profile(profile)
        emit(profile.to_dict(), render=lambda: success(t("profile.created", name=profile.name)))
        return 0

    if action in ("edit",):
        profile = config.get_profile(args.name or "")
        if profile is None:
            fail(t("profile.not_found", name=args.name))
            return 1
        # getattr 兜底：--set / --model 是 parser 挂在 create+edit 上的，程序化构造的
        # Namespace（或旧调用方）可能没有这两个属性，裸读会 AttributeError。
        updates = parse_assignments(getattr(args, "overrides", None) or [], source="--set")
        # 模型路径有两个入口：--model 或 --set model_path=…（parse_assignments 会把
        # 前导 -- 削掉）。两种都必须从 arguments 里摘出去 —— 它由 build_plan 统一以
        # --model-path 下发，留在参数里就重复下发了。--model 优先。
        set_model = updates.pop("model_path", None)
        model_path = getattr(args, "model", None) or set_model or profile.model_path
        merged = Profile(
            name=profile.name,
            model_path=str(model_path),
            # 两侧都归一再合：内置档位存的是 ``--tp-size``，而 --set 给的是同名的
            # 另一种形态，不归一就会变成两个并存的键（UI 显两行、argv 下发两次）。
            arguments={
                **{normalize_flag(k): v for k, v in profile.arguments.items()},
                **{normalize_flag(k): v for k, v in updates.items()},
            },
            # 环境变量是档位的一部分：旧实现重建 Profile 时漏了这一步，
            # 官方 MoE 的 SGLANG_OPT_* 开关在“编辑参数”后就被静默清空了。
            environment={
                **dict(getattr(profile, "environment", {}) or {}),
                **_parse_env(getattr(args, "env", None) or []),
            },
            description=getattr(args, "description", None) or profile.description,
        )
        for key in getattr(args, "unset_env", None) or []:
            merged.environment.pop(str(key), None)
        # ``--unset speculative-algorithm``：删启动参数。档位最常见的下场就是
        # 「从官方高配格导进来，发现这台机器用不上那几条」，只给 --set 不给删除,
        # 用户就只能重建档位。带不带前导 -- 都认（normalize_flag 收拾）。
        for flag in getattr(args, "unset_flags", None) or []:
            merged.arguments.pop(normalize_flag(str(flag)), None)
        if profile.builtin:
            # ProfileStore.save 一律写 builtin=False，于是内置档位被改后变成同名用户
            # 配置（遮蔽内置）。不提醒的话，用户不会知道 delete 之后内置项会又回来。
            info(t("profile.forked_builtin", name=profile.name))
        config.save_profile(merged)
        emit(merged.to_dict(), render=lambda: success(t("profile.saved", name=merged.name)))
        return 0

    if action == "delete":
        name = args.name or ""
        ok = config.delete_profile(name)
        if ok:
            emit({"deleted": True}, render=lambda: success(t("profile.deleted", name=name)))
            return 0
        # 删不动有两种截然不同的原因，以前一律说「未找到档位」：内置档位明明在
        # ``profile list`` 里、``show`` 也打得开，用户只会认为档位坏了。
        if any(p.name == name and p.builtin for p in config.list_profiles()):
            emit(
                {"deleted": False, "builtin": True},
                render=lambda: warn(t("profile.delete_builtin", name=name)),
            )
            return 1
        emit({"deleted": False}, render=lambda: warn(t("profile.not_found", name=name)))
        return 1

    if action == "duplicate":
        source = config.get_profile(args.name or "")
        target = getattr(args, "to", None) or args.file or f"{args.name}-copy"
        if source is None:
            fail(t("profile.need_duplicate"))
            return 2
        clone = Profile(
            name=target,
            model_path=source.model_path,
            arguments=dict(source.arguments),
            environment=dict(getattr(source, "environment", {}) or {}),
            description=source.description,
        )
        config.save_profile(clone)
        emit(clone.to_dict(), render=lambda: success(t("profile.duplicated", name=target)))
        return 0

    if action == "export":
        return _export_profile(config, args)
    if action == "import":
        return _import_profile(config, args)

    fail(t("cli.unknown_action", command="profile", action=action))
    return 2


def _profile_rows(profile: Profile) -> list[tuple[str, Any]]:
    rows = [
        ("model", profile.model_path),
        ("description", profile.description or "-"),
        # 出处：官方配方导入的档位能看见「我是哪份官方文档的第几条命令」，
        # 重导时也是靠它就地更新，用户不用记名字规律。
        ("recipe", getattr(profile, "recipe", "") or "-"),
        ("builtin", "yes" if profile.builtin else "no"),
        ("used", f"{profile.use_count}×"),
    ]
    for key, value in sorted(profile.arguments.items()):
        rows.append((f"arg · {key}", value))
    for key, value in sorted((getattr(profile, "environment", {}) or {}).items()):
        rows.append((f"env · {key}", value))
    return rows


def _parse_env(pairs: list[str]) -> dict[str, str]:
    """``KEY=VALUE`` → dict。值里可以再出现 ``=``，只在第一个等号处切。"""
    environment: dict[str, str] = {}
    for raw in pairs:
        key, sep, value = str(raw).partition("=")
        key = key.strip()
        if not sep or not key:
            warn(t("profile.env_invalid", value=raw))
            continue
        environment[key] = value.strip()
    return environment


def _clip(value: str, width: int) -> str:
    """按显示宽度截断。

    档位名可能很长（``official_qwen3-next-80b-a3b-instruct_v6``）。name 列是
    ``no_wrap``，不截断就会把整张表撑出终端，后面的列被挤成一列一个字母。
    """
    text = str(value or "")
    return text if len(text) <= width else text[: width - 1] + "…"


def _render_profiles(profiles: list[Profile]) -> None:
    if not profiles:
        info(t("profile.empty"))
        return
    table(
        t("profile.title"),
        ["name", "model", "args", "env", "builtin", "used"],
        [
            (
                _clip(p.name, 40),
                _clip(p.model_path or "-", 44),
                len(p.arguments),
                len(getattr(p, "environment", {}) or {}),
                "yes" if p.builtin else "",
                p.use_count,
            )
            for p in profiles
        ],
    )


def _export_profile(config: Any, args: argparse.Namespace) -> int:
    profile = config.get_profile(args.name or "")
    if profile is None:
        fail(t("profile.not_found", name=args.name))
        return 1
    dest = Path(getattr(args, "out", None) or args.file or f"{profile.name}.json")
    try:
        ok = config.export_profile(profile.name, dest)
    except OSError as exc:  # 只读目录、磁盘满：说清楚为什么，别只留一句「失败」
        fail(t("profile.export_failed", error=f"{type(exc).__name__}: {exc}"))
        return 1
    emit(
        {"exported": str(dest) if ok else None},
        render=lambda: (
            success(t("profile.exported", path=dest))
            if ok
            else fail(t("profile.export_failed", error=t("profile.not_found", name=profile.name)))
        ),
    )
    return 0 if ok else 1


def _import_profile(config: Any, args: argparse.Namespace) -> int:
    # profile 子命令共用两个位置参数，``sgl profile import x.json`` 的路径会落在
    # ``name`` 上；不认它就是「读当前目录」，然后报一句没填参数的「导入失败」。
    raw = str(getattr(args, "infile", None) or args.file or args.name or "")
    source = Path(raw)
    if not raw or not source.is_file():
        fail(t("profile.import_missing", path=raw or "-"))
        return 2
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        fail(t("profile.import_failed", error=f"{type(exc).__name__}: {exc}"))
        return 1
    if not isinstance(data, dict):
        fail(t("profile.import_bad_json", kind=type(data).__name__))
        return 1
    try:
        ok = config.import_profile(source, rename=getattr(args, "to", None))
    except (KeyError, TypeError, ValueError) as exc:  # 档位 JSON 字段不对
        fail(t("profile.import_failed", error=f"{type(exc).__name__}: {exc}"))
        return 1
    emit(
        {"imported": ok},
        render=lambda: (
            success(t("profile.imported", path=source))
            if ok
            else fail(t("profile.import_missing", path=source))
        ),
    )
    return 0 if ok else 1


# ------------------------------------------------------------------------ model


def cmd_model(args: argparse.Namespace) -> int:
    config = get_config()
    action = args.action or "list"

    if action == "list":
        from ...config.profiles import recent_models

        models = recent_models(config.recent_models_file)
        discovered = _scan_models(None)
        emit(
            {"recent": models, "discovered": discovered},
            render=lambda: _render_models(models, discovered),
        )
        return 0

    if action == "scan":
        directory = getattr(args, "directory", None)
        found = _scan_models(directory)
        emit(
            {"directory": directory, "models": found},
            render=lambda: table(
                t("model.scan_title", directory=directory or "~"),
                ["model", "path"],
                [(name, path) for name, path in sorted(found.items())],
            ),
        )
        return 0

    if action == "rm":
        from ...config.profiles import recent_models

        path = config.recent_models_file
        models = [m for m in recent_models(path) if m != args.name]
        if len(models) == len(recent_models(path)):
            warn(t("model.not_found", name=args.name))
            return 1
        import json

        path.write_text(json.dumps(models, ensure_ascii=False, indent=2), encoding="utf-8")
        emit({"removed": args.name}, render=lambda: success(t("model.removed", name=args.name)))
        return 0

    fail(t("cli.unknown_action", command="model", action=action))
    return 2


def _scan_models(directory: str | None) -> dict[str, str]:
    """找本地 HF 权重目录：认 ``config.json`` + ``*.safetensors``。

    比 ``ls`` 靠谱的地方在于它顺带过滤掉了只下了半截的目录 —— 那些目录
    起服务时才会以 OOM 或 shape mismatch 的形式暴出来，太晚了。
    """
    roots = (
        [Path(directory).expanduser()]
        if directory
        else [
            Path.home() / ".cache" / "huggingface" / "hub",
            Path.home() / ".cache" / "huggingface" / "hub" / "models--*",
        ]
    )
    found: dict[str, str] = {}
    for root in roots:
        if not root.exists():
            continue
        for config_json in root.glob("**/config.json"):
            weight_dir = config_json.parent
            has_weights = any(weight_dir.glob("*.safetensors")) or any(weight_dir.glob("*.bin"))
            if not has_weights:
                continue
            name = _model_name_of(weight_dir)
            found.setdefault(name, str(weight_dir))
    return found


def _model_name_of(directory: Path) -> str:
    # HF 缓存目录形如 models--Qwen--Qwen2.5-7B-Instruct → Qwen/Qwen2.5-7B-Instruct
    stem = directory.parent.name if directory.name == "snapshots" else directory.name
    if stem.startswith("models--"):
        return stem[len("models--") :].replace("--", "/")
    return stem


def _render_models(models: list[str], discovered: dict[str, str]) -> None:
    if models:
        table(t("model.recent_title"), ["recent"], [(m,) for m in models])
    if discovered:
        table(
            t("model.discovered_title"),
            ["model", "path"],
            [(name, path) for name, path in sorted(discovered.items())][:40],
        )
    if not models and not discovered:
        info(t("model.empty"))


# ----------------------------------------------------------------------- schema


def cmd_schema(args: argparse.Namespace) -> int:
    action = args.action or "show"
    schema = get_schema_manager()
    config = get_config()

    if action in ("show", "list"):
        if args.arg:
            # 参数表以 ``--flag`` 为键，允许用户省掉前导短横线
            flag = args.arg if args.arg.startswith("-") else f"--{args.arg}"
            info_entry = schema.get_argument_info(flag)
            if info_entry is None:
                fail(t("schema.not_found", name=args.arg))
                return 1
            emit(
                {
                    "flag": info_entry.flag,
                    "type": info_entry.type,
                    "default": info_entry.default,
                    "group": info_entry.group,
                    "choices": info_entry.choices,
                    "help": info_entry.help,
                },
                render=lambda: _render_one(info_entry),
            )
            return 0
        entries = schema.list_all_arguments()
        limit = args.limit or 0
        shown = entries[:limit] if limit else entries
        emit(
            {
                "count": len(entries),
                "arguments": [{"flag": e.flag, "type": e.type, "group": e.group} for e in shown],
            },
            render=lambda: _render_schema(shown, len(entries)),
        )
        return 0

    if action == "groups":
        groups = schema.categories()
        # categories 只有分组元数据，条数要从参数表反过来数
        counts: dict[str, int] = {}
        for entry in schema.list_all_arguments():
            counts[entry.group] = counts.get(entry.group, 0) + 1
        rows = [
            (name, meta.get("label", name), counts.get(name, 0), meta.get("description", ""))
            for name, meta in sorted(groups.items(), key=lambda kv: (kv[1].get("order", 99), kv[0]))
        ]
        emit(
            {"groups": {name: counts.get(name, 0) for name in groups}},
            render=lambda: table(
                t("schema.groups_title"), ["group", "label", "args", "description"], rows
            ),
        )
        return 0

    if action == "sync":
        result = config.sync_now(sglang=args.sglang)
        emit(
            {
                "changed": result.changed,
                "total": result.total,
                "added": result.added,
                "removed": result.removed,
                "updated": result.updated,
                "version": result.version,
                "error": result.error,
                "path": str(result.path) if result.path else None,
            },
            render=lambda: _render_sync(result),
        )
        return 0 if not result.error else 1

    if action == "diff":
        return _schema_diff(schema)

    fail(t("cli.unknown_action", command="schema", action=action))
    return 2


def _schema_rows(info_entry: Any) -> list[tuple[str, Any]]:
    return [
        ("type", info_entry.type),
        ("default", info_entry.default),
        ("group", info_entry.group),
        ("choices", ", ".join(map(str, info_entry.choices)) if info_entry.choices else "-"),
        ("help", (info_entry.help or "").replace("\n", " ")[:220]),
    ]


def _warn_if_stale(schema: Any) -> None:
    """表超期就在结果前补一句：只说，不动手同步。

    为什么不自动同步：``sgl schema list`` 是个“看一眼”的动作，而重拉表要 fork 一次
    ``sglang serve --help``（本机几秒）。把这几秒藏在只读命令里是偷用户的。

    只在人读渲染里调用（不进 JSON 输出）：机器读的那一份不该混进一句提示。
    """
    if not schema.is_stale():
        return
    info(t("schema.stale_hint", days=schema.age_days()))


def _render_one(info_entry: Any) -> None:
    """``sgl schema show <参数>`` 的人读视图。"""
    _warn_if_stale(get_schema_manager())
    kv(info_entry.flag, _schema_rows(info_entry))


def _render_schema(entries: list[Any], total: int) -> None:
    _warn_if_stale(get_schema_manager())
    table(
        t("schema.title", total=total),
        ["flag", "type", "default", "group"],
        [(e.flag, e.type, str(e.default)[:20], e.group) for e in entries],
    )
    if total != len(entries):
        info(t("schema.truncated", shown=len(entries), total=total))


def _render_sync(result: SyncResult) -> None:
    if result.error:
        fail(t("schema.sync_failed", error=result.error))
        return
    success(t("schema.sync_done", version=result.version or "?"))
    info(result.summary())


def _schema_diff(schema: Any) -> int:
    """比对随包 schema 与当前 sglang 实际支持的参数（不写盘）。"""
    from ...config.sync import parse_help, run_sglang_help

    config = get_config()
    binary = args_binary(config)
    try:
        help_text = run_sglang_help(binary)
    except Exception as exc:  # noqa: BLE001 - 网络/二进制问题都该变成人话
        fail(t("schema.sync_failed", error=exc))
        return 1
    parsed = parse_help(help_text)
    local = {e.flag for e in schema.list_all_arguments()}
    remote = set(parsed)
    added = sorted(remote - local)
    removed = sorted(local - remote)
    emit(
        {"added": added, "removed": removed},
        render=lambda: _render_diff(added, removed),
    )
    return 0


def args_binary(config: Any) -> str:
    return config.get_sglang_binary() or "sglang"


def _render_diff(added: list[str], removed: list[str]) -> None:
    if not added and not removed:
        success(t("schema.in_sync"))
        return
    if added:
        table(t("schema.added", count=len(added)), ["flag"], [("--" + f,) for f in added])
    if removed:
        table(t("schema.removed", count=len(removed)), ["flag"], [("--" + f,) for f in removed])
    info(t("schema.diff_hint"))
