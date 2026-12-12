"""CLI 输出层：人读走 stderr 之外的 stdout，机器读只走 stdout。

规矩只有一条：``--json`` 时 stdout 必须是**一个**干净 JSON 文档。
所以任何装饰性输出（表格、颜色、进度）在 JSON 模式下都要闭嘴，
提示信息一律改道 stderr —— 否则 ``sgl list --json | jq`` 会直接炸。
"""

from __future__ import annotations

import json
import sys
from typing import Any, Sequence

from rich.console import Console
from rich.table import Table
from rich.text import Text

from ..config.schemas import normalize_flag

# 装饰性输出统一走这个 console；stdout 的裸打印留给 JSON
ui = Console(highlight=False)
err_console = Console(stderr=True, highlight=False)


def info(message: str) -> None:
    """人类可读提示。JSON 模式下改道 stderr，保证 stdout 仍是纯 JSON。"""
    (err_console if _json_mode else ui).print(message)


def success(message: str) -> None:
    info(f"[green]✓[/green] {message}")


def warn(message: str) -> None:
    err_console.print(f"[yellow]![/yellow] {message}")


def fail(message: str) -> None:
    err_console.print(f"[red]✗[/red] {message}")


def plain(message: str) -> None:
    ui.print(message)


_json_mode = False


def set_json_mode(enabled: bool) -> None:
    global _json_mode  # noqa: PLW0603
    _json_mode = bool(enabled)


def is_json_mode() -> bool:
    return _json_mode


def emit(payload: Any, *, render=None) -> None:  # noqa: ANN001
    """JSON 模式打印 payload；否则调用 ``render()`` 画人读视图。"""
    if _json_mode:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")
        sys.stdout.flush()
        return
    if render is not None:
        render()


def table(
    title: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    styles: Sequence[str] | None = None,
) -> None:
    """画一张人读表格（JSON 模式下调不到这里）。

    标题单独打一行，不交给 rich 当 ``Table(title=…)``：rich 会把标题折进**表格
    自己的宽度**里，而 ``kv(profile_name, …)`` 这类调用把长档位名当标题，结果要么
    被截成 ``officia…``，要么按字符折成五六个两三个字母的碎块 —— 恰好把最该看清
    的那一行弄没了。
    """
    tbl = Table(
        header_style="bold cyan",
        show_edge=False,
        pad_edge=False,
        # ``kv()`` 传的是两个空列名：那种两列键值表不需要一行空表头占位
        show_header=any(str(name).strip() for name in columns),
    )
    for i, column in enumerate(columns):
        style = (styles or ["dim"] * len(columns))[i] if styles else "dim"
        tbl.add_column(column, style=style, no_wrap=i == 0)
    for row in rows:
        tbl.add_row(*[("" if cell is None else str(cell)) for cell in row])
    if title:
        ui.print(Text(title, style="bold white"))
    ui.print(tbl)


def kv(title: str, pairs: Sequence[tuple[str, Any]]) -> None:
    """键值两列的紧凑视图。"""
    table(title, ["", ""], [(k, v) for k, v in pairs], styles=["bold", ""])


def fmt_uptime(seconds: float | None) -> str:
    if not seconds or seconds < 0:
        return "-"
    seconds = int(seconds)
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days:
        return f"{days}d {hours:02d}:{minutes:02d}"
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def parse_assignments(items: Sequence[str], *, source: str = "--set") -> dict[str, Any]:
    """把 ``--set key=value`` 列表转成 dict，并尽力还原类型。

    类型还原规则：``true/false`` → bool，纯数字 → int/float，
    ``[...]``/``{...}`` → JSON。理由：``--set tp=4`` 传成字符串 "4" 会被
    下游 schema 判成类型不符，用户不会想到是引号问题。

    键一律过 :func:`normalize_flag`：``tp-size`` / ``tp_size`` / ``--tp-size``
    三种写法归一成 ``--tp-size``，否则下游 ``build_cli_args`` 查不到参数表，
    会把裸词直接递给 sglang。
    """
    out: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            fail(f"{source} expects KEY=VALUE (for a boolean flag write KEY=true), got {item!r}")
            raise SystemExit(2)
        key, _, raw = item.partition("=")
        out[normalize_flag(key)] = coerce(raw.strip())
    return out


def coerce(raw: str) -> Any:
    lowered = raw.lower()
    if lowered in ("true", "yes", "on"):
        return True
    if lowered in ("false", "no", "off"):
        return False
    if lowered in ("null", "none", ""):
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    if raw[:1] in "[{":
        try:
            return json.loads(raw)
        except ValueError:
            pass
    return raw


def parse_passthrough(tokens: Sequence[str]) -> dict[str, Any]:
    """把 ``-- --tp 4 --fp8`` 这类尾巴转成参数字典。

    无值（下一个 token 还是 flag）视为布尔开关；重复 flag 收成 list。
    """
    out: dict[str, Any] = {}
    queue = [t for t in tokens if t not in ("--",)]
    while queue:
        token = queue.pop(0)
        if not token.startswith("-"):
            continue
        flag = normalize_flag(token)
        values: list[str] = []
        while queue and not queue[0].startswith("-"):
            values.append(queue.pop(0))
        if not values:
            out[flag] = True
        elif len(values) == 1:
            out[flag] = coerce(values[0])
        else:
            out[flag] = [coerce(v) for v in values]
    return out
