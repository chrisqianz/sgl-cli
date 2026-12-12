"""系统类子命令：system（info / gpu / doctor）与 lang。"""

from __future__ import annotations

import argparse
from typing import Any

from ...config import get_config
from ...i18n import t
from ...system import get_prober
from ..output import emit, fail, info, plain, success, table, warn

# ----------------------------------------------------------------------- system


def cmd_system(args: argparse.Namespace) -> int:
    action = args.action or "info"
    prober = get_prober()
    report = prober.probe(force=bool(getattr(args, "force", False)))

    if action == "info":
        emit(report.to_dict(), render=lambda: _render_info(report))
        return 0
    if action == "gpu":
        gpu = report.gpu
        emit(gpu, render=lambda: _render_gpu(gpu))
        return 0
    if action == "doctor":
        emit(
            {"healthy": report.healthy, "checks": [c.to_dict() for c in report.checks]},
            render=lambda: _render_doctor(report.checks),
        )
        return 0 if report.healthy else 1
    fail(t("cli.unknown_action", command="system", action=action))
    return 2


def _render_info(report: Any) -> None:
    sglang, python, gpu, cfg = report.sglang, report.python, report.gpu, report.config
    rows = [
        ("sglang", f"{sglang.get('version') or '?'} · {sglang.get('path') or 'not found'}"),
        ("python", f"{python.get('version')} · {python.get('executable')}"),
        ("platform", python.get("platform")),
        ("torch", "yes" if python.get("has_torch") else "no"),
        ("cuda", "yes" if python.get("cuda_available") else "no"),
        ("gpu", f"{len(gpu.get('devices') or [])} × via {gpu.get('backend')}"),
        ("config", f"{cfg.get('dir')}{' (exists)' if cfg.get('has_config') else ' (default)'}"),
        ("logs", cfg.get("logs_dir")),
    ]
    table(t("system.title"), ["", ""], rows, styles=["bold", ""])


def _render_gpu(gpu: dict[str, Any]) -> None:
    devices = gpu.get("devices") or []
    if not devices:
        warn(t("system.gpu_none"))
        if gpu.get("error"):
            info(f"  {gpu['error']}")
        return
    rows = [
        (
            d.get("index", i),
            d.get("name", "GPU"),
            f"{int(d.get('memory_used_mib') or 0)}/{int(d.get('memory_total_mib') or 0)} MiB",
            f"{d.get('utilization'):.0f}%" if d.get("utilization") is not None else "-",
            f"{d.get('temperature')}°C" if d.get("temperature") is not None else "-",
        )
        for i, d in enumerate(devices)
    ]
    table(
        f"{t('system.gpu_title')} · {gpu.get('backend')}",
        ["#", "name", "memory", "util", "temp"],
        rows,
    )


def _render_doctor(checks: list[Any]) -> None:
    marks = {"ok": "[green]✓[/green]", "warn": "[yellow]![/yellow]", "bad": "[red]✗[/red]"}
    for check in checks:
        if check.ok:
            plain(f"{marks['ok']} {check.name:<12} {check.detail}")
            continue
        mark = marks["warn"] if check.severity == "warn" else marks["bad"]
        plain(f"{mark} {check.name:<12} {check.detail}")
        if check.fix:
            info(f"{'':13}→ {check.fix}")
    plain("")
    if all(c.ok or c.severity == "warn" for c in checks):
        success(t("system.doctor_ok"))
    else:
        fail(t("system.doctor_failed"))


# -------------------------------------------------------------------------- lang


def cmd_lang(args: argparse.Namespace) -> int:
    from ...i18n.manager import I18nManager, get_i18n, set_i18n

    config = get_config()
    manager = get_i18n()
    action = args.action or "list"
    options = manager.available_languages()
    codes = [code for code, _label in options]

    if action == "list":
        current = manager.language
        emit(
            {
                "current": current,
                "available": [{"code": code, "label": label} for code, label in options],
            },
            render=lambda: table(
                f"{t('lang.title')} · current={current}",
                ["code", "name", ""],
                [(code, label, "◀" if code == current else "") for code, label in options],
            ),
        )
        return 0

    if action == "set":
        code = args.code
        if not code:
            fail(t("lang.need_code"))
            return 2
        if code not in codes:
            fail(t("lang.unknown", code=code))
            info(t("lang.available", codes=", ".join(codes)))
            return 2
        config.set_language(code)
        config.save()
        set_i18n(I18nManager(language=code))
        success(t("lang.set_done", code=code))
        info(t("lang.set_hint"))
        return 0

    fail(t("cli.unknown_action", command="lang", action=action))
    return 2


def environment_summary() -> dict[str, Any]:
    """给欢迎面板 / 交互菜单用（保持一个入口，别到处 probe）。"""
    return get_prober().probe().to_detection()
