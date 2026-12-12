"""主页面。

版式对齐 vllm-cli 的 ``ui/welcome.py::show_welcome_screen``，一个不少地照搬它的
五段结构：

1. 块字符字标（``bold cyan``，``bright_blue`` 边框，居中）；
2. 居中三行：副标题（``bold yellow``）/ 版本（``dim white``）/ 一句话（``italic green``）；
3. GPU 面板；
4. 系统面板（sglang、Python、作者）；
5. 淡色「按回车继续」面板，然后才进主菜单。

内容换成 sglang 侧的探测结果 —— 环境探测只读一次（:class:`EnvironmentProber` 带缓存），
所以这里可以放心打全。
"""

from __future__ import annotations

import platform as _platform

from rich.align import Align
from rich.panel import Panel
from rich.text import Text

from .. import __author__, __repository__, __version__
from ..i18n import t
from .common import console

# 块字符字标：SGL CLI。逐行等宽（38 列），改字模时务必保持各行长度一致，
# 否则在等宽终端里会阶梯状错位。
LOGO = """\
████  ████  ██       ████  ██    █████
██    ██    ██       ██    ██      ██
████  ██ ██ ██       ██    ██      ██
   ██ ██ ██ ██       ██    ██      ██
████  ████  █████    ████  █████ █████\
"""


def build_logo_panel() -> Panel:
    """字标面板：居中块字符 + 淡蓝边框（vllm-cli 首页第一段）。"""
    return Panel(
        Align.center(Text(LOGO, style="bold bright_cyan")),
        border_style="bright_blue",
        padding=(1, 2),
    )


def build_subtitle() -> list[Text]:
    """居中三行：副标题、版本、一句话简介。"""
    return [
        Text(t("app.subtitle"), style="bold yellow", justify="center"),
        Text(f"v{__version__}", style="dim white", justify="center"),
        Text(t("app.tagline"), style="italic green", justify="center"),
    ]


def build_gpu_panel(detection: dict | None) -> Panel:
    """GPU 面板：卡型号 + 显存。探不到 GPU 时给一句人话，而不是空白。"""
    body = Text()
    gpu = (detection or {}).get("gpu") or {}
    devices = gpu.get("devices") or []
    if not devices:
        if gpu.get("tool"):
            body.append(f"{_MARK_WARN} ", style="bold yellow")
            body.append(t("detect.gpu_none"), style="white")
            body.append(f"  {gpu.get('tool', '')}", style="dim")
        else:
            body.append(f"{_MARK_WARN} ", style="bold yellow")
            body.append(t("detect.gpu_tool_missing"), style="white")
            body.append(f"  {gpu.get('hint', '')}", style="dim")
    for index, device in enumerate(devices[:6], start=1):
        if index > 1:
            body.append("\n")
        body.append(f"{_MARK_OK} ", style="bold green")
        body.append(f"{device.get('name', 'GPU')}".ljust(24), style="white")
        body.append(_device_memory(device), style="dim")
    if len(devices) > 6:
        body.append(f"\n{' ' * 2}+{len(devices) - 6}", style="dim")
    return Panel(body, border_style="bright_black", padding=(1, 2), title=t("system.gpu"))


def build_system_panel(detection: dict | None) -> Panel:
    """系统面板：sglang 版本与路径、Python、作者。"""
    data = detection or {}
    body = Text()
    rows = _system_lines(data)
    for index, line in enumerate(rows):
        body.append(line)
        if index < len(rows) - 1:
            body.append("\n")
    footer = Text(f"{__author__} · {__repository__}", style="dim")
    if body.plain:
        body.append("\n")
    body.append(footer)
    return Panel(body, border_style="bright_black", padding=(1, 2), title=t("system.title"))


def build_welcome_panel(detection: dict | None = None) -> Panel:
    """一屏式紧凑欢迎面板（供不需要整页版式的场合复用，例如脚本化冒烟）。"""
    body = Text()
    title = Text()
    title.append("  sgl-cli  ", style="bold black on bright_cyan")
    title.append(f" v{__version__} ", style="bold cyan")
    title.append(f"  {t('app.subtitle')}  ", style="dim")
    body.append(title)
    body.append(f"\n{t('app.tagline')}", style="white")
    return Panel(
        body,
        border_style="bright_black",
        padding=(1, 2),
        title=Text(" SGLang ", style="bold bright_cyan"),
        title_align="left",
    )


def show_welcome(detection: dict | None = None) -> None:
    """打印主页面并等回车。Ctrl-C / EOF 视作直接放行，不拦着进菜单。"""
    console.clear()
    console.print(build_logo_panel())
    for line in build_subtitle():
        console.print(Align.center(line))
    console.print()
    console.print(build_gpu_panel(detection))
    console.print()
    console.print(build_system_panel(detection))
    console.print()
    console.print(
        Panel(
            Text(t("common.press_enter"), style="bold white"),
            border_style="dim",
            padding=(0, 2),
        )
    )
    try:
        input()
    except (KeyboardInterrupt, EOFError):  # pragma: no cover - 用户按了 Ctrl-C
        pass


# ------------------------------------------------------------------------ 内部


_MARK_OK = "✓"
_MARK_WARN = "!"
_MARK_BAD = "✗"


def _device_memory(device: dict) -> str:
    used = device.get("memory_used_mib")
    total = device.get("memory_total_mib")
    if total in (None, ""):
        return ""
    if used in (None, ""):
        return f"{total}MiB"
    return f"{used}MiB/{total}MiB"


def _system_lines(data: dict) -> list[Text]:
    lines: list[Text] = []
    sglang = data.get("sglang") or {}
    version = sglang.get("version")
    if version:
        lines.append(_line(_MARK_OK, "green", f"sglang {version}", sglang.get("path") or ""))
    else:
        lines.append(_line(_MARK_BAD, "red", t("detect.sglang_missing"), t("detect.install_hint")))

    python = data.get("python") or {}
    if python.get("executable"):
        lines.append(
            _line(
                _MARK_OK,
                "green",
                f"python {python.get('version', '?')}",
                python["executable"],
            )
        )
    platform_line = _platform_line()
    if platform_line:
        lines.append(platform_line)
    return lines


def _platform_line() -> Text | None:
    """本机系统行。

    探测报告里没有 platform 字段，而首页就该顺手告诉你跑在什么上，
    所以直接读标准库，不去动 :class:`ProbeReport` 的形状。
    """
    system = _platform.system()
    if not system:
        return None
    release = _platform.release() or ""
    machine = _platform.machine() or ""
    return _line(_MARK_OK, "green", f"{system} {release}".strip(), machine)


def _line(mark: str, color: str, label: str, detail: str) -> Text:
    text = Text()
    text.append(f"{mark} ", style=f"bold {color}")
    text.append(f"{label:<28}", style="white")
    if detail:
        text.append(detail, style="dim")
    return text
