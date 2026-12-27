"""UI 层公共设施：共享 Console、通用交互 helper。"""

from __future__ import annotations

import getpass
import logging
import os
import sys
from typing import Any, Sequence

from rich.console import Console
from rich.markup import escape

from ..i18n import t

logger = logging.getLogger(__name__)

# 全局共享 Console：所有面板与菜单都用同一个，保证宽度/主题一致。
console = Console(
    color_system="auto" if os.environ.get("NO_COLOR") is None else None,
    highlight=False,
)

# 供 --json 使用：机器可读输出必须与人类输出分流，日志走 stderr。
# rich 的 Console 构造参数是 ``file``（``stdout``/``stderr`` 只是属性），写错会在 import 时就 TypeError。
json_console = Console(file=sys.stdout, highlight=False)
err_console = Console(file=sys.stderr, highlight=False)


def clear() -> None:
    """清屏。看板进入前调用，退出时由调用方负责恢复。"""
    console.clear()


def print_header(title: str, subtitle: str = "") -> None:
    """打印页面标题（非看板页面的统一页眉）。"""
    console.print(f"[bold cyan]{title}[/bold cyan]")
    if subtitle:
        console.print(f"[dim]{subtitle}[/dim]")
    console.print("[dim]" + "─" * min(console.width, 100) + "[/dim]")


def pause(prompt: str | None = None) -> None:
    """阻塞等待回车；EOF/Ctrl-C 直接返回（菜单循环不应被卡住）。

    提示语默认取 ``common.press_enter``，在**调用时**才查译文 —— 写成默认参数
    会在导入期就把语言钉死，``sgl lang set en`` 之后就换不过来了。

    样式必须由 ``console`` 打：内置 ``input()`` 不解析 rich markup，把
    ``[dim]…[/dim]`` 塞进它的 prompt 里，用户看到的就是标签字面量。

    文案走 ``escape()``：改成 console 打之后，调用方传的文本（模型路径、
    日志目录名等）会被当 markup 解释 —— 带方括号就要么报错要么被吃掉。
    """
    text = prompt or t("common.press_enter")
    console.print(f"[dim]{escape(text)}[/dim]", end="")
    try:
        input()
    except EOFError:
        # 管道里读到 EOF：补个换行，免得下一行输出粘在提示后面
        console.print()
    except KeyboardInterrupt:
        pass


def confirm(
    question: str, *, destructive: bool = False, config_enabled: bool = True, default: bool = False
) -> bool:
    """确认对话框。

    ``destructive`` 时要求输入完整 ``yes``（而不是 y），并受
    ``ui.confirm_delete`` 配置控制 —— 关掉后直接放行，供脚本化场景使用。

    ``default`` 决定**空回车**的答案。不答就丢掉刚才劳动成果的场景必须传
    ``default=True``（显示 ``[Y/n]``）—— 真机教训：用户删完 4 条参数，在
    「存进档位？(y/N)」按了回车，等于默默选了不保存，重开一看参数全在。
    """
    if not config_enabled:
        return True
    if destructive:
        suffix = t("common.confirm_yes_suffix")
    else:
        suffix = t("common.confirm_ye_suffix" if default else "common.confirm_yn_suffix")
    try:
        answer = input(f"{question} {suffix} ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    if not answer:
        return default
    return answer == "yes" if destructive else answer in ("y", "yes")


def choose(
    message: str,
    choices: Sequence[str],
    *,
    allow_back: bool = True,
    back_label: str | None = None,
) -> str | None:
    """极简数字选择菜单（不依赖 inquirer 的回退路径）。

    Returns:
        选中的字符串；``"BACK"`` 表示返回；``None`` 表示取消。
    """
    back = back_label or t("common.back")
    items = list(choices) + ([back] if allow_back else [])
    for idx, item in enumerate(items, 1):
        console.print(f"  [cyan]{idx:>2}[/cyan]) {item}")
    try:
        raw = input(f"{message} ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if not raw:
        return "BACK" if allow_back else None
    if not raw.isdigit():
        return None
    idx = int(raw)
    if not 1 <= idx <= len(items):
        return None
    picked = items[idx - 1]
    return "BACK" if picked == back else picked


def prompt_text(
    message: str,
    *,
    default: str = "",
    allow_empty: bool = False,
    password: bool = False,
) -> str | None:
    """读一行自由文本（``unified_prompt`` 只能选，不能打字）。

    Returns:
        输入文本；用户取消（Ctrl-C / EOF）返回 ``None``；
        空输入且 ``allow_empty`` 为假时返回 ``None``。
    """
    # ``[dim]`` 不能交给 ``input()``/``getpass()``（它们不解析 markup），
    # 所以普通输入先由 console 打带样式的提示，再裸 ``input()`` 读一行。
    # 文案与默认值都 ``escape()``：它们可能含方括号，不能当 markup 解释。
    hint = f" [dim]({escape(default)})[/dim]" if default else ""
    plain_hint = f" ({default})" if default else ""
    try:
        if password:
            # getpass 往 /dev/tty 写提示，上不了样式，用纯括号
            raw = getpass.getpass(f"{message}{plain_hint} ")
        else:
            console.print(f"{escape(message)}{hint} ", end="")
            raw = input()
    except (EOFError, KeyboardInterrupt):
        console.print()
        return None
    value = raw.strip()
    if not value:
        return default if allow_empty else None
    return value


def prompt_multiline(message: str) -> str | None:
    """读多行自由文本（粘贴一条多行命令时用）：**空行收尾**。

    ``prompt_text`` 只读一行：用户把 ``sglang serve \\`` 这样的多行命令整段
    粘贴进来时，只拿到第一行 ``sglang serve \\``（尾巴反斜杠 → shlex 直接
    报错），剩下的行还留在 stdin 缓冲里去毒害下一个提示。

    Returns:
        各行以 ``\n`` 拼成的文本；一行都没读到（空行 / Ctrl-C / EOF）返回
        ``None``；读到一半 Ctrl-C / EOF 时返回已读到的部分。
    """
    console.print(f"{escape(message)} ", end="")
    lines: list[str] = []
    try:
        while True:
            raw = input()
            if not raw.strip():
                break
            lines.append(raw)
    except (EOFError, KeyboardInterrupt):
        console.print()
    text = "\n".join(lines).strip()
    return text or None


def human_bytes(num: float | None) -> str:
    """字节数 → 人类可读；``None`` 显 ``n/a``（见 DESIGN §4.1 诚实原则）。"""
    if num is None:
        return "n/a"
    value = float(num)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TiB"  # pragma: no cover


def human_num(num: float | None, *, precision: int = 1, unit: str = "") -> str:
    """大数字加千分位；``None`` 显 ``n/a`` 而非 0。"""
    if num is None:
        return "n/a"
    value = float(num)
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.2f}M{unit}"
    if abs(value) >= 10_000:
        return f"{value / 1000:.1f}k{unit}"
    return f"{value:,.{precision}f}{unit}" if precision else f"{int(value):,}{unit}"


def pct(value: float | None, *, digits: int = 1) -> str:
    """0~1 的比例 → 百分比字符串；越界夹到 [0,100]。"""
    if value is None:
        return "n/a"
    return f"{max(0.0, min(1.0, float(value))) * 100:.{digits}f}%"


def render_kv_table(rows: Sequence[tuple[str, Any]], *, title: str = "") -> Any:
    """两列 key/value 表（各页面复用的最小表格工厂）。"""
    from rich.table import Table

    table = Table(
        title=title or None,
        box=None,
        show_header=False,
        pad_edge=False,
        border_style="dim",
    )
    table.add_column("key", style="dim", no_wrap=True)
    table.add_column("value", overflow="fold")
    for key, value in rows:
        table.add_row(str(key), "-" if value is None else str(value))
    return table
