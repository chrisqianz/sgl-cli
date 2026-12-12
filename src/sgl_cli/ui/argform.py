"""参数表单：把 sglang 的参数表变成「选」，不是「背」。

这个模块存在的理由是项目的第一原则 —— **没人该为了启动一个模型去记参数名**。
菜单里以前让人手敲 ``name=value``，那等于把记参数的活儿还给用户；现在改成三段：

1. 按分组浏览（分组和中文名来自 ``argument_categories.json``）；
2. 选中一条按它的 ``ui``/``type`` 给控件 —— 布尔三态（启用 / 显式关闭 / 取消设置）、
   choice 给列表、数字与字符串给输入框并带默认值；
3. 存盘或启动前用 :func:`build_serve_command` 回显真实 argv —— 所见即所发。

参数表里没有、但档位里已经写着的键（比如 ``sgl import`` 从官方文档带进来的新参数）
单独列成「表外参数」一组：看得见、删得掉，不会被表单悄悄吞掉。

所有交互走项目自己的 :mod:`sgl_cli.ui.navigation` / :mod:`sgl_cli.ui.common`
（``inquirer`` 单选 + 富文本），不引第二套输入框架。
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import shutil
from pathlib import Path
from typing import Any, Callable, Iterable

from ..config.ranking import importance_of
from ..config.schemas import ArgumentInfo, get_schema_manager, normalize_flag
from ..i18n import t
from ..i18n.manager import get_i18n
from .common import console, prompt_text
from .navigation import BACK, unified_prompt

logger = logging.getLogger(__name__)

#: 哨兵：区分「用户没动它」与「用户把它删了」。空值本身是有意义的答案。
_KEEP = object()
_OTHER = "__other__"
_MORE = "__more__"

#: 参数表自动补全每个进程只试一次：拉不到就不该每次开表单都再等一次 ``sglang --help``。
_sync_attempted = False


def _is_baseline(schema: Any) -> bool:
    """这张表是不是还是随包那份精简底表。

    得用包含判断：底表里的 source 写的是一整句
    「bundled baseline (run sgl sync against an installed sglang)」，
    只比等于 "bundled" 的话自动同步永远不会触发。
    """
    return "bundled" in str(getattr(schema, "source", "") or "").lower()


def _source_label(schema: Any) -> str:
    """表头里的来源。底表要说清楚是没检测到 sglang，不然会让人以为是工具缺功能。"""
    if _is_baseline(schema):
        return t("argform.source_bundled")
    # 表可能是测试里的桩对象（只带了界面用得上的几个字段），所以拿 getattr 探。
    stale_of = getattr(schema, "is_stale", None)
    if callable(stale_of) and stale_of():
        age_of = getattr(schema, "age_days", None)
        age = age_of() if callable(age_of) else None
        if age is not None:
            return t("argform.source_stale", days=age)
    # 没过期就只报来源、不加天数：常年挂一句「0 天前同步」是噪音；更要紧的是
    # 早先那版让天数把来源整段顶掉，而「表从哪来」恰是参数找不到时的第一行线索。
    return t("argform.source_synced")


def _ensure_full_table() -> None:
    """本地参数表还只是随包那份精选表时，先从本机装的 sglang 拉全量。

    为什么必须自动：随包那份只有几十条常用参数，冷门一点的（``--cuda-graph-max-bs``、
    ``--tool-call-parser``）就不在里面 —— 要人自己去想名字、自己背 ``name=value``，
    正是这个项目要消灭的事。``sgl config sync`` 还在，但不该是前提。

    顺带管版本漂移：sglang 一升级（比如从 release 换到带新模型的分支），参数表还停在
    旧版本 —— 新增参数不在表里、删掉的参数还勾得到，「sglang 一更新就能跑」就断在这。
    本机版本和表记的版本对不上，同样自动重拉。

    拉不到（没装 sglang、不在 PATH、help 超时）就 quietly 用精简表，不挡启动路。
    """
    global _sync_attempted  # noqa: PLW0603 - 进程级一次性开关
    if _sync_attempted:
        return
    _sync_attempted = True
    schema = get_schema_manager()
    baseline = _is_baseline(schema)
    from ..config import get_config

    config = get_config()
    binary = config.get_sglang_binary()
    if not _is_executable(binary):
        return
    stale = False if baseline else _table_is_stale(schema, binary)
    if not baseline and not stale:
        return
    console.print(f"  [dim]{t('argform.resyncing' if stale else 'argform.syncing')}[/dim]")
    try:
        config.sync_now(sglang=binary)
    except Exception as exc:  # noqa: BLE001 - 拉不到就用精简表，别把启动堵死
        logger.warning("argument table sync failed: %s", exc)
        return
    config.invalidate_schema_cache()  # 表按配置目录缓存在 ConfigManager 上，不清等于白同步
    # 这行原来写的是 ``get_schema_manager.cache_clear()``（那时它确实挂 @lru_cache），
    # 而缓存是进程级的：表按配置目录存，进程里谁先问谁定调 —— ``sgl --config-dir B``
    # 会拿 A 目录（甚至 ~/.config/sgl-cli）同步出的大表判「这参数不存在」而拦下启动。
    # memo 挪到 ConfigManager.schema_manager（跟目录走），同步完作废它就行。


def _table_is_stale(schema: Any, binary: str) -> bool:
    """表是 sglang A 同步的、本机现在是 sglang B → 旧了。任何一头拿不到版本就不动。"""
    from ..config.sync import _probe_version

    try:
        current = _probe_version(str(binary))
    except Exception as exc:  # noqa: BLE001 - 探测失败维持现状，旧表好过没有表
        logger.debug("sglang version probe failed; keeping table: %s", exc)
        return False
    recorded = schema.sglang_version
    return bool(current and recorded and current != recorded)


def _is_executable(binary: str) -> bool:
    """能真的执行才算。只看 PATH 会把 venv 里装的 sglang 漏掉。

    那个路径可能是人手写进配置的，奇怪字符（NUL、换行）不该把表单开坑。
    """
    try:
        candidate = Path(binary).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return True
        return shutil.which(binary) is not None
    except (OSError, ValueError):  # 路径写歪了：当成“没装”，回到精简表
        logger.debug("unusable sglang binary path %r", binary)
        return False


def _table_note(schema: Any, count: int) -> str:
    """表头那行小字：表从哪里来、哪个 sglang 版本、多少条。

    让人一眼看出「这个参数找不到」到底是 sglang 太新、还是本机根本没装。
    """
    return t(
        "argform.table_note",
        count=count,
        version=schema.sglang_version or "?",
        source=_source_label(schema),
    )


def _lang() -> str:
    """当前界面语言。参数表里的说明是中英文混排的，得知道用哪种标签。"""
    return get_i18n().language


def _group_label(group: str, meta: dict[str, Any]) -> str:
    label = str(meta.get("label_en") if _lang() == "en" else meta.get("label")) or group
    return label


def _ordered_groups(groups: Iterable[str]) -> list[tuple[str, str]]:
    """``[(group, 显示名)]``，按 ``argument_categories.json`` 的 ``order`` 排。

    表里没登记的组（sync 时 sglang 新增了分组）落在最后，用组名本身当标题，
    免得新分组因为缺一条目录数据而根本不出现。
    """
    schema = get_schema_manager()
    known: list[tuple[int, str, str]] = []
    rest: list[tuple[str, str]] = []
    for group in groups:
        meta = schema.category_meta(group) or {}
        if not meta.get("label") and not meta.get("label_en"):
            rest.append((group, group))
            continue
        try:
            order = int(meta.get("order", 99))
        except (TypeError, ValueError):
            order = 99
        known.append((order, group, _group_label(group, meta)))
    known.sort(key=lambda item: (item[0], item[1]))
    rest.sort()
    return [(group, label) for _order, group, label in known] + rest


def _summary(info: ArgumentInfo) -> str:
    """一行帮助：截断，别把选择列表撑爆。"""
    text = " ".join(str(info.help or "").split())
    return text[:70] + "…" if len(text) > 70 else text


def _value_text(info: ArgumentInfo, value: Any) -> str:
    if value is True:
        return t("argform.on")
    if value is False:
        return t("argform.off")
    return str(value)


#: 「清空这项」的输入哨兵。这是给老手的快捷通路；**发现性**由 :func:`_value_action`
#: 的动作菜单负责 —— 删除必须是方向键选得到的选项，让用户记一个 ``-`` 已经违背
#: 这个工具的立意（真机用户想删 ``--speculative-*``，在表单里找遍也没有删除入口）。
#: ``-`` 单独成值在数字与字符串参数里都不是合法输入，借来用没有歧义。
CLEAR_TOKENS = frozenset({"-", "--", "\uff0d"})

#: 动作菜单里「去输新值」的结果哨兵。
_EDIT = object()


def _value_action(info: ArgumentInfo, current: Any) -> Any:
    """已有值的自由输入框先问这一屏：改值还是删掉。

    布尔/choice 的「不设置」本来就躺在选项里，数字/文本原来只有一个回填现值的
    输入框 —— 删除无处可点。这一屏把它补成看得见的选项；回车默认落在「改值」，
    改数字的老路径只多一次回车，没变难。
    """
    picked = unified_prompt(
        "value_action",
        t("argform.value_actions", flag=info.flag, value=_value_text(info, current)),
        [t("argform.change_value"), t("argform.unset_action")],
        default=t("argform.change_value"),
    )
    if picked is None or picked == BACK:
        return _KEEP
    return None if picked == t("argform.unset_action") else _EDIT


def _value_message(info: ArgumentInfo, current: Any) -> str:
    """数字/文本输入那一行的提示。已有值时把「怎么清空」写出来，不写就等于没有。"""
    if current is None or current is _KEEP:
        return t("argform.value_prompt", flag=info.flag, help=_summary(info))
    return t("argform.value_prompt_edit", flag=info.flag, help=_summary(info))


def _prompt_number(info: ArgumentInfo, current: Any) -> Any:
    """数字输入：回车 = 保留现值；输 ``-`` = 取消设置；非法输入重新问，不硬塞给 sglang。"""
    while True:
        raw = prompt_text(
            _value_message(info, current),
            default="" if current in (None, _KEEP) else str(current),
            allow_empty=True,
        )
        if raw is None:
            return _KEEP
        raw = raw.strip()
        if raw in CLEAR_TOKENS:
            return None  # 显式清空（空行做不到：那会拿回回填的默认值）
        if not raw:
            return None  # 没有回填默认值时（本来就没设），空行同样是「不设置」
        try:
            return int(raw) if info.type in ("int", "integer") else float(raw)
        except ValueError:
            console.print(f"  [red]{t('argform.invalid_number', value=raw)}[/red]")


def edit_argument(info: ArgumentInfo, current: Any) -> Any:
    """编辑单条参数。

    Returns:
        新值；``_KEEP`` 表示用户没改；``None`` 表示「取消设置」（要删掉这个键）。
    """
    has_default = info.default is not None
    hint = (
        t("argform.current", value=_value_text(info, current))
        if current is not None
        else (t("argform.default", value=_value_text(info, info.default)) if has_default else "")
    )
    message = f"{info.flag}  {hint}".strip()

    if info.ui == "toggle" or info.is_bool:
        picked = unified_prompt(
            "bool",
            message,
            [t("argform.on"), t("argform.off"), t("argform.unset")],
            default=(
                t("argform.on")
                if current is True
                else t("argform.off")
                if current is False
                else t("argform.unset")
            ),
        )
        if picked is None or picked == BACK:
            return _KEEP
        if picked == t("argform.on"):
            return True
        if picked == t("argform.off"):
            return False
        return None

    if info.ui == "select" or info.choices:
        choices = [str(c) for c in (info.choices or [])]
        if current is not None and str(current) not in choices:
            choices.insert(0, str(current))
        picked = unified_prompt(
            "choice",
            message,
            [*choices, t("argform.unset")],
            default=str(current) if current is not None else None,
        )
        if picked is None or picked == BACK or picked == t("argform.unset"):
            return _KEEP if picked == BACK or picked is None else None
        # choice 里也可能混着数字（``--schedule-policy`` 之外少数 int 选项）
        if info.is_numeric:
            try:
                return int(picked) if info.type in ("int", "integer") else float(picked)
            except ValueError:
                return picked
        return picked

    # 布尔/choice 在上面自带「不设置」选项；自由输入框（数字/文本/列表）这里
    # 补上对等的删除入口 —— 已有值时先给一屏「改值 / 取消设置」。
    if current is not None and current is not _KEEP:
        action = _value_action(info, current)
        if action is not _EDIT:
            return action

    if info.is_numeric:
        return _prompt_number(info, current)

    current_list = current if isinstance(current, (list, tuple)) else None
    raw = prompt_text(
        _value_message(info, current),
        default=(
            ", ".join(str(item) for item in current_list)
            if current_list is not None
            else ("" if current is None else str(current))
        ),
        allow_empty=True,
    )
    if raw is None:
        return _KEEP
    raw = raw.strip()
    if raw in CLEAR_TOKENS or not raw:
        return None  # ``-`` 显式清空；空行只在没有回填默认值时才是「不设置」
    if info.ui == "json" or raw[:1] in "[{":
        import json

        try:
            return json.loads(raw)
        except ValueError:  # 原样交给 sglang，它自己会抱怨
            return raw
    # 多值参数（--lora-paths 这类）：逗号分隔比 Python repr 好输入，也比 JSON 好记。
    if current_list is not None:
        return [part.strip() for part in raw.split(",") if part.strip()]
    return raw


def _apply(values: dict[str, Any], flag: str, result: Any) -> bool:
    """把 :func:`edit_argument` 的结果写回 ``values``；返回是否真的改了。"""
    if result is _KEEP:
        return False
    if result is None:
        values.pop(flag, None)
    else:
        values[flag] = result
    return True


def _edit_one(schema: Any, values: dict[str, Any], flag: str) -> None:
    info = schema.get_argument_info(flag) or ArgumentInfo(flag=flag, group="advanced")
    _apply(values, flag, edit_argument(info, values.get(flag)))


def _search_flow(schema: Any, values: dict[str, Any], *, pool: list[ArgumentInfo]) -> None:
    """在一个池子里搜参数名/说明，选中即编辑，回到搜索结果继续挑。"""
    keyword = prompt_text(t("argform.search_prompt"), allow_empty=True)
    if keyword is None:
        return
    needle = keyword.strip().lower()
    hits = [
        info
        for info in pool
        if not needle or needle in info.flag.lower() or needle in str(info.help).lower()
    ]
    if not hits:
        console.print(f"  [yellow]{t('argform.no_match', keyword=keyword)}[/yellow]")
        return
    labels = [
        f"{'★ ' if info.flag in values else '  '}{info.flag}  {_summary(info)}"
        for info in hits[:200]
    ]
    picked = unified_prompt("arg", t("argform.search_results", count=len(hits)), labels)
    if picked is None or picked == BACK:
        return
    _edit_one(schema, values, hits[labels.index(picked)].flag)


def _manual_flow(values: dict[str, Any]) -> None:
    """兜底入口：确实想直接敲 ``name=value``（比如脚本里抄来的一行）。"""
    from ..cli.output import parse_assignments  # 延迟导入：UI 不该在导入期依赖 CLI 层

    raw = prompt_text(t("argform.manual_prompt"), allow_empty=True)
    if not raw:
        return
    try:
        parsed = parse_assignments(raw.split())
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - 输入不合法就说人话，别退出整个菜单
        console.print(f"  [red]{t('argform.manual_bad', error=exc)}[/red]")
        return
    for flag, value in parsed.items():
        values[normalize_flag(flag)] = value


def _group_rows(
    by_group: dict[str, list[ArgumentInfo]], values: dict[str, Any], extras: list[str]
) -> tuple[list[str], list[tuple[str, str | None]]]:
    """分组屏的选项与它们背后的动作，两个列表一一对位。

    不靠显示文本反解分组：翻译文案里出现 ``★`` 或 ``[dim]`` 就会选错组。
    """
    rows = _ordered_groups(by_group)
    if extras:
        rows = rows + [(_OTHER, t("argform.untitled_group"))]
    labels = [t("argform.search_all"), t("argform.manual")]
    entries: list[tuple[str, str | None]] = [("search", None), ("manual", None)]
    for group, label in rows:
        if group == _OTHER:
            labels.append(f"  {label}")
        else:
            pool = by_group.get(group, [])
            mark = "★ " if _group_has_values(pool, values) else "  "
            labels.append(f"{mark}{label}  [dim]{_group_count(pool, values)}[/dim]")
        entries.append(("group", group))
    labels.append(t("argform.done"))
    entries.append(("done", None))
    return labels, entries


def browse_arguments(
    initial: dict[str, Any] | None = None,
    *,
    title: str = "",
    exclude: Iterable[str] = (),
    on_preview: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any] | None:
    """分组浏览 + 编辑参数，返回最终的 ``{--flag: value}``。

    Args:
        initial: 已有参数（档位编辑时传档位的 ``arguments``）。
        exclude: 不在表单里出现的 flag（模型路径由上面单独问，见 ``menu``）。
        on_preview: 每次改完都会拿到最新参数表，用来回显 argv。

    Returns:
        参数字典；用户 Ctrl-C 取消时返回 ``None``（调用方据此放弃整次操作）。
    """
    _ensure_full_table()
    schema = get_schema_manager()
    values: dict[str, Any] = dict(initial or {})
    skip = {normalize_flag(flag) for flag in exclude}
    pool = [info for info in schema.list_all_arguments() if info.flag not in skip]
    by_group: dict[str, list[ArgumentInfo]] = {}
    for info in pool:
        by_group.setdefault(info.group, []).append(info)
    # 表里没有、但档位里写着的键：给个能看见能删的地方
    extras = sorted(flag for flag in values if flag not in {info.flag for info in pool})

    while True:
        labels, entries = _group_rows(by_group, values, extras)
        heading = title or t("argform.title")
        picked = unified_prompt(
            "group", f"{heading}  [dim]{_table_note(schema, len(pool))}[/dim]", labels
        )
        if picked is None:
            return None  # Ctrl-C：整个表单作废，调用方不要存盘
        if picked == BACK or picked not in labels:
            return values
        kind, payload = entries[labels.index(picked)]
        if kind == "done":
            return values
        if kind == "search":
            _search_flow(schema, values, pool=pool)
        elif kind == "manual":
            _manual_flow(values)
        elif payload == _OTHER:
            _edit_other(values, extras)
        else:
            _group_flow(schema, values, by_group[payload or "advanced"])
        extras = sorted(flag for flag in values if flag not in {info.flag for info in pool})
        if on_preview is not None:
            on_preview(values)


def _group_has_values(pool: list[ArgumentInfo], values: dict[str, Any]) -> bool:
    return any(info.flag in values for info in pool)


def _group_count(pool: list[ArgumentInfo], values: dict[str, Any]) -> str:
    return f"{sum(1 for info in pool if info.flag in values)}/{len(pool)}"


#: 组内屏一次铺多少条。真装的 sglang 一组能到上百条，全铺 = 用户用方向键挖宝。
_GROUP_PAGE = 40


def _effective_importance(info: ArgumentInfo) -> str:
    """老表/测试桩没写 ``importance`` 时，按 flag 规则现算。

    不能直接信 ``info.importance == "normal"``：随包表与旧同步表都没有这个字段，
    那样会把 ``--tp-size`` 也当成普通参数，「常用在前」又失效了。
    """
    if info.importance and info.importance != "normal":
        return info.importance
    return importance_of(info.flag, info.group)


def _filter_by_keyword(pool: list[ArgumentInfo], keyword: str) -> list[ArgumentInfo]:
    needle = keyword.strip().lower()
    if not needle:
        return pool[:_GROUP_PAGE]
    return [
        info for info in pool if needle in info.flag.lower() or needle in str(info.help).lower()
    ][:_GROUP_PAGE]


def _group_labels(
    shown: list[ArgumentInfo],
    values: dict[str, Any],
    *,
    big: bool,
    more: int = 0,
) -> tuple[list[str], list[ArgumentInfo | str | None]]:
    """组内屏的选项与它们对应的动作。

    ``None`` = 「换个过滤词」，``_MORE`` = 「展开更多参数」。
    """
    labels: list[str] = [t("argform.change_filter")] if big else []
    entries: list[ArgumentInfo | str | None] = [None] if big else []
    for info in shown:
        labels.append(f"{'★ ' if info.flag in values else '  '}{info.flag}  {_summary(info)}")
        entries.append(info)
    if more:
        labels.append(t("argform.more_args", count=more))
        entries.append(_MORE)
    return labels, entries


def _group_flow(schema: Any, values: dict[str, Any], pool: list[ArgumentInfo]) -> None:
    """组内屏：先铺常用项，其余收进「更多参数」。

    500 多条参数里大部分一辈子用不上。旧实现按 ``priority`` 取前 40 条，同步表
    的 priority 又全都一样，结果就是按字母序挖宝。现在按 importance 先分层，
    关键项一屏能看完，想找冷门参数再展开或输关键词。
    """
    if not pool:
        return
    important = [info for info in pool if _effective_importance(info) in ("critical", "high")]
    important_flags = {info.flag for info in important}
    rest = [info for info in pool if info.flag not in important_flags]
    view = important or rest
    more = rest if important else []
    keyword = ""
    filter_asked = False
    while True:
        big = len(view) > _GROUP_PAGE
        if big and not filter_asked:
            keyword = _ask_filter()
            filter_asked = True
        shown = _filter_by_keyword(view, keyword)
        if not shown:
            console.print(f"  [yellow]{t('argform.no_match', keyword=keyword)}[/yellow]")
            return
        labels, entries = _group_labels(shown, values, big=big, more=len(more))
        heading = t("argform.group_title", count=len(shown))
        if important and view is important:
            heading = t("argform.common_title") + "  " + heading
        if big:
            heading += f"  [dim]{t('argform.showing', shown=len(shown), total=len(view))}[/dim]"
        picked = unified_prompt("arg", heading, labels)
        if picked is None or picked == BACK or picked not in labels:
            return
        chosen = entries[labels.index(picked)]
        if chosen is _MORE:
            view = rest
            more = []
            keyword = ""
            filter_asked = False
            continue
        keyword = _ask_filter() if chosen is None else keyword
        if isinstance(chosen, ArgumentInfo):
            _edit_one(schema, values, chosen.flag)


def _ask_filter() -> str:
    return prompt_text(t("argform.filter_prompt"), allow_empty=True) or ""


def _edit_other(values: dict[str, Any], extras: list[str]) -> None:
    """「表外参数」屏：本地参数表不认识的键，看得见也能删。"""
    while True:
        labels = [
            f"  {flag}  [dim]{_value_text(ArgumentInfo(flag=flag), values.get(flag))}[/dim]"
            for flag in extras
        ]
        picked = unified_prompt("other", t("argform.untitled_group"), [*labels, t("argform.done")])
        if picked is None or picked == BACK or picked == t("argform.done"):
            return
        flag = extras[labels.index(picked)]
        confirm_delete = unified_prompt(
            "how", t("argform.other_prompt", flag=flag), [t("argform.delete"), t("argform.keep")]
        )
        if confirm_delete == t("argform.delete"):
            values.pop(flag, None)
            extras = [item for item in extras if item != flag]
            if not extras:
                return


_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def browse_environment(
    initial: dict[str, str] | None = None,
    *,
    title: str = "",
) -> dict[str, str] | None:
    """编辑启动子进程的环境变量（``KEY=VALUE``）。

    官方 MoE 配方里 ``SGLANG_OPT_FP8_WO_A_GEMM=1`` 这类开关决定成败，但它是
    env 不是参数，参数表单装不下。单独一屏：列出、添加、改值、删除都在这儿，
    存进 ``Profile.environment`` 后启动时随子进程一起下发。
    """
    values = {str(k): str(v) for k, v in (initial or {}).items()}
    heading = title or t("argform.env_title")
    while True:
        keys = sorted(values)
        labels = [f"  {key} = {values[key]}" for key in keys]
        labels.extend([t("argform.env_add"), t("argform.done")])
        picked = unified_prompt("env", heading, labels)
        if picked is None:
            return None  # Ctrl-C：调用方什么都不存
        if picked == BACK or picked == t("argform.done"):
            return values
        if picked == t("argform.env_add"):
            key = prompt_text(t("argform.env_key"))
            if key is None:
                continue
            key = key.strip()
            if not key:
                continue
            if not _ENV_KEY.match(key):
                console.print(f"  [red]{t('argform.env_bad_key', key=key)}[/red]")
                continue
            value = prompt_text(
                t("argform.env_value", key=key),
                default=values.get(key, ""),
                allow_empty=True,
            )
            if value is None:
                continue
            values[key] = value.strip()
            continue

        index = labels.index(picked)
        if index >= len(keys):
            continue
        key = keys[index]
        action = unified_prompt(
            "env_action",
            t("argform.env_actions", key=key),
            [t("argform.env_edit"), t("argform.env_delete")],
        )
        if action is None or action == BACK:
            continue
        if action == t("argform.env_delete"):
            values.pop(key, None)
            continue
        if action == t("argform.env_edit"):
            value = prompt_text(
                t("argform.env_value", key=key),
                default=values.get(key, ""),
                allow_empty=True,
            )
            if value is not None:
                values[key] = value.strip()


def render_argv(
    model_path: str,
    arguments: dict[str, Any],
    *,
    binary: str = "sglang",
    host: str | None = None,
    port: int | None = None,
    environment: dict[str, str] | None = None,
    enable_metrics: bool | None = None,
    use_launch_module: bool = False,
) -> str:
    """把要发出去的 argv 拼成一行，用于存盘/启动前最后一次确认。

    直接借用真正启动时那条 :func:`~sgl_cli.server.process.build_serve_command` ——
    预览和实发必须是同一个函数，否则「预览对了、启动却不一样」迟早会发生。
    env 不是 argv 的一部分，但少了它预览就不完整：按 shell 前缀拼在最前面。
    """
    from ..server.process import build_serve_command

    merged = dict(arguments)
    if host:
        merged.setdefault("--host", host)
    if port:
        merged.setdefault("--port", port)
    if enable_metrics:
        # 真正启动时 manager 会自动注入 --enable-metrics；预览不补这一条，
        # 用户看到的和实际跑的就差一个开关。
        merged.setdefault("--enable-metrics", True)
    argv = build_serve_command(binary, model_path, merged, use_launch_module=use_launch_module)
    prefix = [
        f"{key}={shlex.quote(str(value))}" for key, value in sorted((environment or {}).items())
    ]
    return " ".join([*prefix, *(str(part) for part in argv)])
