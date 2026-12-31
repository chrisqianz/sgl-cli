"""服务生命周期子命令：serve / stop / list / dashboard / logs。"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

from ...config import get_config
from ...config.profiles import add_recent_model, record_run
from ...config.schemas import normalize_flag
from ...i18n import t
from ...server import ServerManager, get_server_manager
from ...server.client import HEALTH_TIMEOUT, ServerClient
from ...server.remote import RemoteServerHandle
from ..output import (
    emit,
    fail,
    fmt_uptime,
    info,
    is_json_mode,
    parse_assignments,
    parse_passthrough,
    plain,
    success,
    table,
    warn,
)

logger = logging.getLogger(__name__)


def _merge_arguments(
    profile_args: dict[str, Any] | None,
    sets: list[str],
    passthrough: list[str] | None,
) -> dict[str, Any]:
    """优先级：显式 ``--set`` / 尾巴参数 > profile > 配置默认（后者由 manager 兜）。"""
    arguments: dict[str, Any] = dict(profile_args or {})
    arguments.update(parse_assignments(sets) if sets else {})
    if passthrough:
        arguments.update(parse_passthrough(passthrough))
    return arguments


# ------------------------------------------------------------------------ serve

# sgl 自己的开关写到 ``--`` 后面就会变成 sglang 的参数（argparse REMAINDER 就是这么定的），
# 于是 ``--dry-run`` 被当成 sglang 的未知参数、整个命令直接失败。这些名字 sglang
# 一个都没有，看见就提醒，别让人对着 usage 猜。``--host/--port/--enable-metrics``
# 不进这个集合 —— sglang 真有这些，写到 ``--`` 后面是合法透传。
_SHADOWED_CLI_FLAGS = frozenset(
    {
        "--dry-run",
        "--json",
        "--profile",
        "--background",
        "--no-wait",
        "--dashboard",
        "--set",
        "--ready-timeout",
    }
)


def _warn_shadowed_cli_flags(passthrough: list[str] | None) -> None:
    if not passthrough:
        return
    # normalize_flag 出来带 ``--``，集合里也得是带破折号的形态
    hit = sorted({normalize_flag(token) for token in passthrough} & _SHADOWED_CLI_FLAGS)
    if hit:
        warn(t("serve.shadowed_flags", flags=", ".join(hit)))


def _serve_dry_run(
    manager: ServerManager,
    args: argparse.Namespace,
    profile: Any,
    model: str,
    arguments: dict[str, Any],
) -> int:
    """``sgl serve --dry-run``：只把要执行的东西说清楚，一个进也不开。"""
    plan = manager.build_plan(
        model_path=model,
        host=args.host,
        port=args.port,
        arguments=arguments,
        enable_metrics=args.enable_metrics,
        environment=profile.environment if profile else None,
        from_profile=profile.arguments if profile else None,
    )
    emit(
        {
            "dry_run": True,
            "command": plan.command_line(),
            "binary": plan.binary,
            "model_path": plan.model_path,
            "host": plan.host,
            "port": plan.port,
            "arguments": plan.arguments,
            "environment": plan.environment,
            "metrics_enabled": plan.metrics_enabled,
            "log_file": plan.log_file,
            "warnings": plan.warnings,
            # 看板与脚本要看得到「哪些参数本地表不认识」，不能只缩在 warnings 里
            "unknown_arguments": plan.unknown_arguments,
        },
        render=lambda: _render_plan(plan),
    )
    return 0


def _record_usage(
    config: Any,
    profile: Any,
    model: str,
    arguments: dict[str, Any] | None = None,
    *,
    ok: bool = True,
) -> None:
    """启动结束后记住「档位 + 模型 + 这组参数 + 结果」。

    这些数据以前只存在于数据结构里，没有任何写入方：``use_count`` 永远是 0，
    最近模型与使用历史永远是空的。失败也记（不合并），因为「上次在这台机器上
    用这组参数也没起来」和「起来了」一样值钱。记录失败只记日志 ——
    学习是附加价值，不能影响已经起来的服务。
    """
    try:
        record_run(
            config.usage_history_file,
            model=model,
            profile=profile.name if profile is not None else None,
            arguments=arguments,
            ok=ok,
        )
        if not ok:
            return
        if profile is not None:
            config.profile_store.mark_used(profile.name)
        add_recent_model(config.recent_models_file, model)
    except Exception as exc:  # noqa: BLE001 - 学习失败不能把服务带崩
        logger.warning("failed to record usage: %s", exc)


def _serve_started(
    manager: Any,
    args: argparse.Namespace,
    profile: Any,
    model: str,
    arguments: dict[str, Any],
    config: Any,
) -> int:
    background = args.background or not args.wait_ready
    try:
        handle = manager.start(
            model_path=model,
            host=args.host,
            port=args.port,
            arguments=arguments,
            enable_metrics=args.enable_metrics,
            environment=profile.environment if profile else None,
            from_profile=profile.arguments if profile else None,
            ready_timeout=args.ready_timeout or 900.0,
            wait_ready=not background,
            on_progress=(None if is_json_mode() else _progress),
        )
    except KeyboardInterrupt:
        # 子进程用 start_new_session=True 独立成组，终端 Ctrl-C 只打到
        # sgl-cli 本身 —— 服务进程不会跟着死。以前直接 130 退出，进程
        # 静默留在后台。这里必须明说：保持后台还是强制中止。
        _record_usage(config, profile, model, arguments, ok=False)
        return _handle_interrupt(manager)
    except Exception:  # noqa: BLE001 - 记一笔再原样抛出，学习不能改变退出码
        # 「真起来了」才算这台机器上验证过的组合；没起来的也留痕 ——
        # 同一个档位/模型下次再进来时，「上次用这组参数也没起来」同样是信息。
        _record_usage(config, profile, model, arguments, ok=False)
        raise
    if handle is None:  # pragma: no cover - dry_run 才可能
        return 1

    _record_usage(config, profile, model, arguments, ok=True)

    payload = {
        "base_url": handle.base_url,
        "pid": handle.pid,
        "port": _port_of(handle.base_url),
        "model_path": handle.model_path,
        "status": handle.status(),
        "log_file": str(log_file)
        if (log_file := getattr(getattr(handle, "process", None), "log_file", None))
        else None,
        "warnings": list(getattr(handle, "warnings", []) or []),
    }
    emit(payload, render=lambda: _render_started(handle))

    if args.dashboard:
        from ...ui.dashboard import DashboardApp

        app = DashboardApp(handle, config=config)
        # 与 ``dashboard`` 命令一致：默认 overview。直接 run() 会用已存
        # panes（overview 与网格撞行、被裁掉）→ 看起来还是旧布局。
        app.apply_layout_preset("overview")
        return app.run()
    if not background and handle.status() == "healthy":
        info(t("serve.hint_dashboard"))
    return 0


def _handle_interrupt(manager: Any) -> int:
    """启动等待被 Ctrl-C 打断时：服务进程还在跑，问用户怎么办。

    交互终端：显式选「保持后台运行」或「强制中止」，再按 Ctrl-C 一次
    视作中止（别让用户以为按了没反应）。非交互（管道 / 脚本）：没有人
    能回答，直接停掉并返回 130 —— 绝不留一个无人认领的后台进程。
    """
    try:
        handle = manager.handle
    except Exception:  # noqa: BLE001 - 探测失败就按「没进程」处理
        handle = None
    if handle is None or not handle.running:
        return 130
    if not sys.stdin.isatty():
        manager.stop()
        return 130
    from ...ui.navigation import unified_prompt

    picked = unified_prompt(
        "interrupt",
        t("serve.interrupt_title"),
        [t("serve.interrupt_keep"), t("serve.interrupt_stop")],
        allow_back=False,
        default=t("serve.interrupt_keep"),
    )
    if picked == t("serve.interrupt_keep"):
        info(t("serve.interrupt_keep_hint"))
        return 0
    manager.stop()
    info(t("serve.interrupt_stopped"))
    return 130


def cmd_serve(args: argparse.Namespace) -> int:
    manager = get_server_manager()
    config = get_config()

    profile = config.get_profile(args.profile) if args.profile else None
    if args.profile and profile is None:
        # 不说「档位不存在」而说「缺少模型路径」，会把人引到完全错的方向上。
        fail(t("profile.not_found", name=args.profile))
        info(t("serve.profile_list_hint"))
        return 2
    model = args.model or (profile.model_path if profile else None)
    arguments = _merge_arguments(
        profile.arguments if profile else None, args.overrides, args.passthrough
    )
    # ``--set model_path=/path`` 以前会被后面的清理循环直接 pop 掉，然后报
    # “缺少模型路径” —— 用户明明给了。这里先把它取出来参与模型选择，再清理。
    set_model = arguments.pop("--model-path", None) or arguments.pop("--model", None)
    model = args.model or set_model or (profile.model_path if profile else None)
    if not model:
        fail(t("serve.need_model"))
        if profile is not None:
            # 选的是档位，缺的是档位里的模型 —— 报「用 sgl serve <模型>」等于没说：
            # 用户已经决定用这个档位了，该告诉他怎么把它补全。
            info(t("serve.need_model_profile", name=profile.name))
        else:
            info(t("serve.need_model_hint"))
        return 2
    # 菜单的参数表单直接给类型好的字典（bool 就是 bool、int 就是 int），只有 CLI 那条路
    # 需要走 name=value 解析；放在最后合并 —— 表单里看到的是用户最后的意图。
    arguments.update(getattr(args, "arguments", None) or {})
    _warn_shadowed_cli_flags(args.passthrough)
    # 模型路径由 build_plan 统一以 --model-path 下发；用户从 --set / profile 里
    # 带进来的同名键要摘掉，否则重复下发。键形态过 normalize_flag，
    # 手写的 profiles.json（不带 -- 的旧键）也能挡到。
    for _key in ("model-path", "model"):
        arguments.pop(_key, None)
        arguments.pop(normalize_flag(_key), None)

    if args.dry_run:
        return _serve_dry_run(manager, args, profile, model, arguments)
    return _serve_started(manager, args, profile, model, arguments, config)


def _progress(message: str) -> None:
    info(f"  {message}")


def _render_plan(plan: Any) -> None:
    plain(f"[bold]{t('serve.plan')}[/bold]")
    plain(f"  binary   : [cyan]{plan.binary}[/cyan]")
    plain(f"  model    : [cyan]{plan.model_path}[/cyan]")
    plain(f"  endpoint : [cyan]http://{plan.host}:{plan.port}[/cyan]")
    plain(f"  metrics  : {'on' if plan.metrics_enabled else 'off'}")
    plain(f"  log file : {plan.log_file}")
    for key, value in sorted((getattr(plan, "environment", None) or {}).items()):
        plain(f"  env {key} = {value}")
    for key, value in sorted(plan.arguments.items()):
        plain(f"  {key} = {value}")
    plain(f"  command  : [bold]{plan.command_line()}[/bold]")
    for warning in plan.warnings:
        warn(warning)
    info(t("serve.dry_run_note"))


def _render_started(handle: Any) -> None:
    rows = [
        ("url", handle.base_url),
        ("pid", handle.pid),
        ("status", handle.status()),
        ("model", handle.model_path),
    ]
    table(t("serve.started"), ["", ""], rows, styles=["bold", "cyan"])
    # 真启动时也要把提醒说到：以前只有 --dry-run 看得到 warnings
    for warning in getattr(handle, "warnings", None) or []:
        warn(warning)
    if not handle.metrics_enabled:
        warn(t("serve.metrics_off_hint"))


def _port_of(base_url: str) -> int | None:
    try:
        return int(base_url.rsplit(":", 1)[-1].strip("/"))
    except ValueError:
        return None


# ------------------------------------------------------------------------- stop


def cmd_stop(args: argparse.Namespace) -> int:
    manager = get_server_manager()
    port = _target_port(args.target)

    if args.all_servers or (port is None and args.target in (None, "all")):
        stopped = _stop_all(manager)
        emit(
            {"stopped": stopped},
            render=lambda r=stopped: (
                success(t("stop.all_done", count=len(r))) if r else warn(t("stop.none"))
            ),
        )
        return 0

    result = manager.stop(port=port, force_after=0.1 if args.force else 8.0)
    emit(
        {"port": port, "result": result},
        render=lambda: success(t("stop.done", port=port, result=result)),
    )
    return 0


def _target_port(target: str | None) -> int | None:
    if target is None:
        return None
    try:
        return int(target)
    except ValueError:
        return None


def _stop_all(manager: ServerManager) -> list[int]:
    stopped: list[int] = []
    for port, _pid in _discover_pids(manager):
        try:
            manager.stop(port=port, force_after=3.0)
            stopped.append(port)
        except Exception as exc:  # noqa: BLE001 - 尽力而为，逐个报
            warn(t("stop.failed", port=port, error=exc))
    if manager.running and manager.handle is not None:
        own = _port_of(manager.handle.base_url)
        if own is not None and own not in stopped:
            manager.stop(port=own)
            stopped.append(own)
    return stopped


# ------------------------------------------------------------------------- list


def cmd_list(args: argparse.Namespace) -> int:
    manager = get_server_manager()
    while True:
        rows = _collect_rows(manager)
        emit(
            {"servers": rows, "generated_at": time.time()},
            render=lambda r=rows: _render_list(r),
        )
        if not args.watch or is_json_mode():
            return 0 if rows else 0
        try:
            time.sleep(2.0)
        except KeyboardInterrupt:  # pragma: no cover - 交互退出
            return 0


def _collect_rows(manager: ServerManager) -> list[dict[str, Any]]:
    """pid 文件 + 端口探测 + ``/health`` 三路合一。

    只信 pid 文件会漏掉 k8s/systemd 起的服务端，只信端口又会把别的
    HTTP 服务当成推理服务，所以端口开着还要 ``/health`` 点一下才算数。
    """
    rows: list[dict[str, Any]] = []
    seen: set[int] = set()

    for port, pid in _discover_pids(manager):
        seen.add(port)
        rows.append(_probe(port, pid, managed=True))

    handle = manager.handle
    if handle is not None:
        port = _port_of(handle.base_url)
        if port not in seen:
            rows.append(
                {
                    "port": port,
                    "pid": handle.pid,
                    "managed": True,
                    "healthy": handle.healthy(),
                    "status": handle.status(),
                    "url": handle.base_url,
                    "uptime": handle.uptime,
                    "model": handle.model_path,
                }
            )

    # 配置默认端口常被"别人"占着，单独标出来，省得用户以为是自己起的
    default_port = int(manager.config.get_server_defaults().get("port") or 30000)
    if default_port not in seen and ServerManager.port_in_use(default_port):
        rows.append(_probe(default_port, None, managed=False))
    return rows


def _probe(port: int, pid: int | None, *, managed: bool) -> dict[str, Any]:
    base_url = f"http://127.0.0.1:{port}"
    client = ServerClient(base_url, timeout=1.5)
    # 先问 /ready（不跑生成）；老版本没这端点才退回 /health，并给它足预算 ——
    # /health 会真跑一次生成，1.5 秒超时会把「起来了」误判成「没起来」。
    ready = client.ready()
    healthy = ready if ready is not None else client.health(timeout=HEALTH_TIMEOUT)
    model = ""
    if healthy:
        try:
            info = client.model_info()
            model = str(info.get("data", [{}])[0].get("id", "")) if info else ""
        except Exception:  # noqa: BLE001 - 列服务不该因为一个字段失败整体报错
            model = ""
    return {
        "port": port,
        "pid": pid,
        "managed": managed,
        "healthy": healthy,
        "status": "healthy" if healthy else ("stale" if pid is None else "zombie"),
        "url": base_url,
        "uptime": None,
        "model": model,
    }


def _discover_pids(manager: ServerManager) -> list[tuple[int, int | None]]:
    """从 state 目录的 ``server-<port>.pid`` 复原"本工具起过哪些服务"。"""
    state_dir = manager.config.logs_dir.parent
    found: list[tuple[int, int | None]] = []
    if not state_dir.exists():
        return found
    for path in sorted(state_dir.glob("server-*.pid")):
        try:
            port = int(path.stem.rsplit("-", 1)[-1])
            pid = int(path.read_text(encoding="utf-8").strip())
        except (ValueError, OSError):
            path.unlink(missing_ok=True)
            continue
        if not _pid_alive(pid):
            path.unlink(missing_ok=True)
            continue
        found.append((port, pid))
    return found


def _pid_alive(pid: int) -> bool:
    try:
        import psutil

        return psutil.pid_exists(pid)
    except ImportError:  # pragma: no cover - psutil 是硬依赖，这里只是兜底
        import os

        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


def _render_list(rows: list[dict[str, Any]]) -> None:
    if not rows:
        info(t("list.empty"))
        return
    table(
        t("list.title"),
        ["port", "pid", "status", "managed", "uptime", "model"],
        [
            (
                r["port"],
                r["pid"] or "-",
                "[green]healthy[/green]" if r["healthy"] else f"[red]{r['status']}[/red]",
                "sgl" if r["managed"] else "external",
                fmt_uptime(r["uptime"]),
                (r["model"] or "-")[:48],
            )
            for r in rows
        ],
    )


# -------------------------------------------------------------------- dashboard


def cmd_dashboard(args: argparse.Namespace) -> int:
    manager = get_server_manager()
    config = get_config()

    handle = _resolve_target(manager, args)
    if handle is None:
        fail(t("dashboard.no_target"))
        info(t("dashboard.no_target_hint"))
        return 1

    if args.once:
        frame = handle.poll() if hasattr(handle, "poll") else {}
        emit(_frame_payload(handle, frame), render=lambda: _render_once(handle, frame))
        return 0

    from ...ui.dashboard import DashboardApp

    app = DashboardApp(
        handle, config=config, refresh_ms=args.refresh_ms, history_length=args.history
    )
    if args.layout and not app.apply_layout_preset(args.layout):
        fail(t("dashboard.unknown_layout", name=args.layout))
        return 2
    elif not args.layout and not args.pane:
        # 没指定布局 → 默认 overview（新看板）。预设会关掉非预设窗口，
        # 否则已存的 overview 与网格 pane 格子撞行、plan_layout 会把前者裁掉。
        # 想看别的布局用 --layout grid/ops/perf/focus。
        app.apply_layout_preset("overview")
    if args.pane:
        shown = app.show_only(args.pane)
        unknown = [pid for pid in args.pane if pid not in shown]
        if unknown:
            fail(t("dashboard.unknown_panes", panes=", ".join(unknown)))
        if not shown:
            return 2
    return app.run()


def _resolve_target(manager: ServerManager, args: argparse.Namespace) -> Any:
    """优先本机自管的句柄，其次 --url / 端口 探测外部服务端。

    ``--logs-path`` 只对远端句柄有意义：SGLang 不供日得接口，不递给
    :class:`RemoteServerHandle` 的话看板就只有日得窗口是空的。
    """
    log_file = getattr(args, "log_file", None)
    if args.url:
        return RemoteServerHandle(base_url=args.url, log_file=log_file)
    if manager.handle is not None and manager.handle.running and args.port is None:
        return manager.handle
    port = args.port or int(manager.config.get_server_defaults().get("port") or 30000)
    if (
        manager.handle is not None
        and _port_of(manager.handle.base_url) == port
        and manager.handle.running
    ):
        return manager.handle
    if ServerManager.port_in_use(port):
        return RemoteServerHandle(base_url=f"http://127.0.0.1:{port}", log_file=log_file)
    return None


def _frame_payload(handle: Any, frame: dict[str, Any]) -> dict[str, Any]:
    loads = frame.get("loads")
    prometheus = frame.get("prometheus")
    gpu = frame.get("gpu")
    sessions = frame.get("sessions")
    return {
        "url": getattr(handle, "base_url", None),
        "status": handle.status() if hasattr(handle, "status") else "unknown",
        "loads": loads.to_dict() if loads is not None else None,
        "prometheus": prometheus.to_dict() if prometheus is not None else None,
        "gpu": gpu.to_dict() if gpu is not None else None,
        "sessions": sessions.summary() if sessions is not None else None,
    }


def _render_once(handle: Any, frame: dict[str, Any]) -> None:
    payload = _frame_payload(handle, frame)
    rows = [(k, v) for k, v in payload.items() if k != "url"]
    table(f"{t('dashboard.once_title')} · {payload['url']}", ["", ""], rows, styles=["bold", ""])


# ----------------------------------------------------------------------- logs


def cmd_logs(args: argparse.Namespace) -> int:
    # 远端服务端没有日志接口，只能让用户把引擎日志文件路径交出来
    explicit = getattr(args, "log_file", None)
    if explicit:
        path: Path | None = Path(explicit).expanduser()
        if path is not None and not path.exists():
            fail(t("logs.path_not_found", path=path))
            return 1
    else:
        path = _latest_log(args.port)
    if path is None:
        fail(t("logs.not_found", port=args.port or "*"))
        return 1

    lines = _read_lines(path, args.lines)
    lines = _filter_lines(lines, grep=args.grep, level=args.level)

    if args.json:
        emit({"file": str(path), "lines": lines}, render=None)
        return 0
    if not args.raw:
        from ...server.logs import detect_level

        colors = {"error": "red", "warning": "yellow", "debug": "dim"}
        for line in lines:
            level = detect_level(line)
            plain(f"[{colors.get(level, 'white')}]{line}[/]") if level in colors else plain(line)
    else:
        for line in lines:
            plain(line)

    if args.follow:
        return _follow(path, args)
    return 0


def _latest_log(port: int | None) -> Path | None:
    logs_dir = get_config().logs_dir
    if not logs_dir.exists():
        return None
    pattern = f"sglang-{port}-*.log" if port else "sglang-*.log"
    candidates = sorted(logs_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def _read_lines(path: Path, count: int | None) -> list[str]:
    """读日志尾部。``count is None`` = 全文（菜单里那项 “显示完整日志” 要的语义）。"""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
        return lines if count is None else lines[-max(1, count) :]
    except OSError as exc:
        fail(t("logs.read_failed", error=exc))
        return []


def _filter_lines(lines: list[str], *, grep: str | None, level: str | None) -> list[str]:
    from ...server.logs import detect_level

    out = lines
    if grep:
        needle = grep.lower()
        out = [ln for ln in out if needle in ln.lower()]
    if level:
        order = {"debug": 0, "info": 1, "warning": 2, "error": 3}
        threshold = order.get(level, 0)
        out = [ln for ln in out if order.get(detect_level(ln), 1) >= threshold]
    return out


def _follow(path: Path, args: argparse.Namespace) -> int:  # pragma: no cover - 交互
    info(t("logs.following", path=path))
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        fh.seek(0, 2)
        try:
            while True:
                line = fh.readline()
                if not line:
                    time.sleep(0.2)
                    continue
                out = _filter_lines([line.rstrip("\n")], grep=args.grep, level=args.level)
                for shown in out:
                    plain(shown)
        except KeyboardInterrupt:
            return 0
