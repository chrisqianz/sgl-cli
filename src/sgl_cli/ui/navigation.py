"""菜单导航：继承 vllm-cli 的 ``unified_prompt`` / ``prompt_choice`` 模式。

关键点：向用户**显示译文标签**，但**返回稳定的 ASCII value** —— 切换语言不破坏
脚本化调用与配置文件的稳定性。
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Iterable, Sequence

import inquirer

from ..i18n import t
from .common import console

logger = logging.getLogger(__name__)

BACK = "BACK"

#: 白名单：只有这些标签会被 :func:`_plain` 剥掉。刻意**不收** ``b`` / ``i`` / ``u``
#: 这类单字母别名 —— 用户可见文本里出现 ``[i]`` 的概率不为零，宁可少剥也别吃掉内容。
_OWN_TAGS = (
    "dim",
    "bold",
    "italic",
    "underline",
    "reverse",
    "strike",
    "red",
    "green",
    "yellow",
    "blue",
    "magenta",
    "cyan",
    "white",
    "black",
)
_TAG_RE = re.compile(r"\[/?(?:" + "|".join(_OWN_TAGS) + r")(?:\s+[^\]]*)?\]")


def _plain(text: str) -> str:
    """剥掉我们自己写的样式标签。

    ``inquirer`` 是用 ``readchar`` + ``print`` 自己画列表的，**不经过 rich**：
    把 ``[dim]0/44[/dim]`` 当选项文本交给它，屏幕上就原样出现
    ``模型  [dim]0/44[/dim]``（参数分组屏就是这么露出来的）。

    只按白名单剥**我们自己那批**标签，不用 ``Text.from_markup`` 一把梭：
    给用户看的字符串里本来就带方括号 —— ``pip install 'sglang[all]'``、
    ``--json-args {"a": 1}``、``[{pane}]`` —— 交给 rich 解析会把它们当标签吃掉，
    那是比标签泄漏更糟的错（内容没了，而且没人报错）。
    """
    raw = str(text)
    if "[" not in raw:
        return raw
    return _TAG_RE.sub("", raw)


def _display_map(items: Sequence[str]) -> tuple[list[str], dict[str, str]]:
    """``(给 inquirer 看的文本, 显示文本 → 原始文本)``。

    返回值必须还是调用方传进来的那个字符串：上层到处在用
    ``labels.index(picked)`` 反解下标，去完标签再返回就对不上号了。
    """
    shown: list[str] = []
    lookup: dict[str, str] = {}
    for original in items:
        display = _plain(original)
        if display in lookup and lookup[display] != original:
            # 两条只差样式的标签会变成同一个显示文本：保留第一条并留痕，
            # 真实场景极少，但宁可看得见也别静默选错。
            logger.warning("choice labels collide after stripping markup: %r", original)
        else:
            lookup.setdefault(display, original)
        shown.append(display)
    return shown, lookup


class BackRequested(Exception):
    """用户选择「返回」。"""


def unified_prompt(
    key: str,
    message: str,
    choices: Sequence[str],
    *,
    allow_back: bool = True,
    default: str | None = None,
) -> str | None:
    """单列选择框，返回选中的显示文本。

    Returns:
        选中项；选择「返回」时返回 ``"BACK"``；用户 Ctrl-C 时返回 ``None``。
    """
    items: list[str] = list(choices)
    if allow_back:
        items.append(t("common.back"))
    if not items:
        return None
    shown, lookup = _display_map(items)
    picked_default = (
        shown[items.index(default)] if default in items else (shown[0] if shown else None)
    )
    answers = inquirer.prompt(
        [
            inquirer.List(
                key,
                message=_plain(message),
                choices=shown,
                default=picked_default,
            )
        ],
        theme=_theme(),
    )
    if answers is None:
        return None
    answered = answers.get(key)
    if answered is None:  # 选中项拿不到当作作废，不往下拿 None 当键查
        return None
    value = lookup.get(answered, answered)
    if allow_back and value == t("common.back"):
        return BACK
    return value


def prompt_choice(
    key: str,
    message: str,
    choices: Sequence[tuple[str, str]],
    *,
    allow_back: bool = True,
    default: str | None = None,
) -> str | None:
    """显示标签、返回 value 的选择框。

    Args:
        choices: ``[(value, label), ...]``，value 必须是稳定 ASCII。
    """
    if not choices:
        return None
    labels = {value: label for value, label in choices}
    items: list[str] = [label for _, label in choices]
    if allow_back:
        items.append(t("common.back"))
    shown, lookup = _display_map(items)
    default_label = labels.get(default or "")
    picked_default = (
        shown[items.index(default_label)]
        if default_label in items
        else (shown[0] if shown else None)
    )
    answers = inquirer.prompt(
        [
            inquirer.List(
                key,
                message=_plain(message),
                choices=shown,
                default=picked_default,
            )
        ],
        theme=_theme(),
    )
    if answers is None:
        return None
    answered = answers.get(key)
    if answered is None:  # 同上：拿不到回答就作废，不拿 None 去查表
        return None
    picked = lookup.get(answered, answered)
    if allow_back and picked == t("common.back"):
        return BACK
    for value, label in choices:
        if label == picked:
            return value
    logger.warning("choice label not mapped back to value: %r", picked)
    return None


def run_menu(
    title: str,
    actions: Sequence[tuple[str, str, Callable[[], object]]],
    *,
    allow_back: bool = True,
    clear: bool = True,
    render_header: Callable[[], Any] | None = None,
    extra: Sequence[tuple[str, str, Callable[[], object]]] = (),
) -> str:
    """通用菜单循环。

    Args:
        actions: ``[(i18n_key_or_label, action_value, handler), ...]``。
        extra: 追加项（分隔线不参与，仅用于「退出」这类固定项）。

    Returns:
        ``"back"`` 或 ``"quit"``。
    """
    entries = list(actions) + list(extra)
    while True:
        if clear:
            console.clear()
        if render_header is not None:
            render_header()
        labels = [label if _is_translated(label) else t(label) for _, label, _ in entries]
        if allow_back:
            labels.append(t("common.back"))
        picked = unified_prompt("menu", title, labels, allow_back=False)
        if picked is None or picked == BACK:
            return "back"
        if picked == t("common.quit"):
            return "quit"
        index = labels.index(picked)
        if index >= len(entries):
            continue
        handler = entries[index][2]
        try:
            result = handler()
        except BackRequested:
            continue
        except KeyboardInterrupt:
            return "back"
        if result in ("back", "quit"):
            return str(result)


def _is_translated(label: str) -> bool:
    """已是可读文案（含空格或中文）就直接用，否则当 i18n key 查。"""
    return " " in label or any(
        "\u4e00" <= ch <= "\u9fff" for ch in label
    )  # i18n-ignore CJK 区间边界，不是文案


def _theme(term: Any | None = None):
    """统一 inquirer 配色。

    inquirer 3.x 的 ``theme.Question`` / ``theme.List`` 是 ``themes.py`` 里现造的 namedtuple，
    渲染时字段值被**直接插进 f-string**（``render/console/__init__.py``：
    ``{tq.brackets_color}[{tq.mark_color}?…``），所以必须赋 blessed 的 ANSI 串，赋颜色名
    （``"bright_cyan"``）会把字面量打到屏幕上。2.x 的 ``brackets_token`` 在 3.x 已被
    ``brackets_color`` 取代，字段不存在就跳过 —— 两个大版本都不崩。

    Args:
        term: 可选 blessed 终端；非 tty 下 blessed 不输出 ANSI，测试里传
            ``Terminal(force_styling=True)`` 才能断言到真转义串。
    """
    from blessed import Terminal
    from inquirer.themes import Default

    styled = term or Terminal()
    theme = Default()
    wanted: dict[str, dict[str, str]] = {
        "List": {"selection_color": styled.bright_cyan},
        "Question": {"mark_color": styled.bright_cyan, "brackets_color": styled.bright_cyan},
    }
    for section, fields in wanted.items():
        target = getattr(theme, section, None)
        if target is None:
            continue
        for field, value in fields.items():
            if hasattr(target, field):
                setattr(target, field, value)
    return theme


def choose_one(items: Iterable[str], message: str, *, default: str | None = None) -> str | None:
    """无返回项的单选，用于"就选一个"的场景。"""
    return unified_prompt("pick", message, list(items), allow_back=False, default=default)
