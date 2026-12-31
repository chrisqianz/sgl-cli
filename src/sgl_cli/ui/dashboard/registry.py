"""Pane 注册表与布局。

注册表是 pane 的唯一真相来源：``app.py`` 问它"现在该显示哪些、按什么顺序、怎么摆"，
自己不做任何面板决策。布局计算放在这里（而不是散落进 app），是因为它需要同时考虑
终端宽度、pane 的 ``min_width`` 与用户的自定义布局，逻辑有点绕，值得单独测。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Iterable

from .pane import PaneSpec

logger = logging.getLogger(__name__)

# 默认布局：id → (列, 行, 权重)。**故意让第一屏就同时看到会话/并发/性能/KV**，
# 这是本工具相对朴素 log tailing 的核心价值，不该让用户先翻菜单。
# 网格：``(column, row, weight)``。``alerts`` 占满顶部一整行 —— 告警是“抬头就
# 该看到”的东西，放进已有的三行里会被挤成两条字。行号由 ``_group_rows`` 从 cells
# 推导，因此这里插一行不会要求 app.py 同步改。  # 见 ADR-3
DEFAULT_CELLS: dict[str, tuple[int, int, int]] = {
    # 4 排：指标 3+3、运维 2、日志独占整排。
    # - 一排四个窗口会被 plan_layout 按最小宽度裁掉最轻的那个（GPU 整块消失过）。
    # - 日志要看得到内容：独占整排 = 不限宽（真机截断不是行数不够，是列宽不够），
    #   高度也按需求分到最多（``_row_heights`` 把余数给需求最大的行）。
    # (列, 行, 权重) —— 权重只影响同排内的宽度比例。
    "session": (0, 0, 3),
    "concurrency": (1, 0, 2),
    "throughput": (2, 0, 3),
    "kv_cache": (0, 1, 3),
    "gpu": (1, 1, 2),
    "scheduler": (2, 1, 3),
    "alerts": (0, 2, 2),
    "latency": (1, 2, 3),
    "logs": (0, 3, 1),
    # overview 预设：顶栏独占一行、吞吐双卡一排、资源+会话延迟一排、请求表独占一行。
    # 这些 pane 默认不启用（见 panes/__init__），格子只在 --layout overview 时生效。
    "overview_header": (0, 0, 1),
    "decode": (0, 1, 1),
    "prefill": (1, 1, 1),
    "resources": (0, 2, 1),
    "session_latency": (1, 2, 1),
    "recent_requests": (0, 3, 1),
}


@dataclass
class LayoutCell:
    """一个 pane 在网格里占据的位置。"""

    pane_id: str
    column: int
    row: int
    weight: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "pane": self.pane_id,
            "col": self.column,
            "row": self.row,
            "weight": self.weight,
        }


@dataclass
class Layout:
    """布局计算结果：按行分组的单元格。"""

    cells: list[LayoutCell] = field(default_factory=list)
    columns: int = 3
    hidden: list[str] = field(default_factory=list)

    def rows(self) -> list[list[LayoutCell]]:
        """返回 ``[行][单元格]``，行内按列排序，行之间按行号排序。"""
        if not self.cells:
            return []
        by_row: dict[int, list[LayoutCell]] = {}
        for cell in self.cells:
            by_row.setdefault(cell.row, []).append(cell)
        return [sorted(by_row[row], key=lambda c: c.column) for row in sorted(by_row)]

    def column_weights(self, row: list[LayoutCell]) -> list[int]:
        return [max(1, cell.weight) for cell in row]

    def cell(self, pane_id: str) -> LayoutCell | None:
        return next((c for c in self.cells if c.pane_id == pane_id), None)

    def order(self) -> list[str]:
        """焦点环的初始顺序：逐行、行内逐列。"""
        return [cell.pane_id for row in self.rows() for cell in row]

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "cells": [c.to_dict() for c in self.cells],
            "hidden": list(self.hidden),
        }


class PaneRegistry:
    """pane 的注册表 + 可见性 + 布局计算。"""

    def __init__(self) -> None:
        self._panes: dict[str, PaneSpec] = {}
        self._enabled: dict[str, bool] = {}
        self._overrides: dict[str, tuple[int, int, int]] = {}

    # ---- 注册 ----

    def register(self, spec: PaneSpec, *, replace: bool = False) -> PaneSpec:
        """登记一个 pane。

        Args:
            spec: 要登记的声明。
            replace: 同名 id 已存在时是否覆盖；``False`` 时抛 :class:`ValueError`，
                避免两个模块悄悄抢同一个 id。

        Returns:
            登记后的 ``spec``（便于 ``@registry.register`` 式写法）。
        """
        if not spec.id:
            raise ValueError("pane id must be non-empty")
        if spec.render is None or not callable(spec.render):
            raise ValueError(f"pane {spec.id!r} needs a callable render()")
        if spec.id in self._panes and not replace:
            raise ValueError(f"pane {spec.id!r} is already registered")
        self._panes[spec.id] = spec
        self._enabled.setdefault(spec.id, spec.enabled_by_default)
        return spec

    def unregister(self, pane_id: str) -> bool:
        removed = self._panes.pop(pane_id, None) is not None
        self._enabled.pop(pane_id, None)
        return removed

    def clear(self) -> None:
        self._panes.clear()
        self._enabled.clear()
        self._overrides.clear()

    # ---- 查询 ----

    def __contains__(self, pane_id: object) -> bool:
        return pane_id in self._panes

    def __len__(self) -> int:
        return len(self._panes)

    def get(self, pane_id: str) -> PaneSpec | None:
        return self._panes.get(pane_id)

    def must_get(self, pane_id: str) -> PaneSpec:
        spec = self._panes.get(pane_id)
        if spec is None:
            raise KeyError(f"unknown pane {pane_id!r}")
        return spec

    def all(self) -> list[PaneSpec]:
        """全部 pane，按 ``(group, order, id)`` 稳定排序。"""
        return sorted(self._panes.values(), key=lambda s: (s.group, s.order, s.id))

    def ids(self) -> list[str]:
        return [spec.id for spec in self.all()]

    def groups(self) -> dict[str, list[PaneSpec]]:
        grouped: dict[str, list[PaneSpec]] = {}
        for spec in self.all():
            grouped.setdefault(spec.group, []).append(spec)
        return grouped

    def enabled(self) -> list[PaneSpec]:
        return [spec for spec in self.all() if self._enabled.get(spec.id, True)]

    def is_enabled(self, pane_id: str) -> bool:
        return bool(self._enabled.get(pane_id, False))

    def disabled_ids(self) -> list[str]:
        return [spec.id for spec in self.all() if not self._enabled.get(spec.id, True)]

    # ---- 开关 ----

    def set_enabled(self, pane_id: str, enabled: bool) -> bool:
        """设置可见性。未知 id 返回 ``False``（菜单里点了个已下线的 pane 不该炸）。"""
        if pane_id not in self._panes:
            return False
        self._enabled[pane_id] = bool(enabled)
        return True

    def toggle(self, pane_id: str) -> bool | None:
        """翻转可见性；返回新状态，未知 id 返回 ``None``。"""
        if pane_id not in self._panes:
            return None
        self._enabled[pane_id] = not self._enabled.get(pane_id, True)
        return self._enabled[pane_id]

    def enable_all(self) -> None:
        for pane_id in self._panes:
            self._enabled[pane_id] = True

    # ---- 偏好持久化 ----

    def apply_prefs(self, prefs: dict[str, Any] | None) -> None:
        """从 ``config.yaml`` 的 ``ui.dashboard.panes`` 恢复可见性与布局覆盖。

        未知 id 直接忽略：这样旧版本存的偏好不会在新版本里报错，删掉的 pane 也会静默失效。
        """
        if not prefs:
            return
        panes = prefs.get("panes") or {}
        for pane_id, entry in panes.items():
            if pane_id not in self._panes or not isinstance(entry, dict):
                continue
            if "enabled" in entry:
                self._enabled[pane_id] = bool(entry["enabled"])
            cell = entry.get("cell")
            if isinstance(cell, (list, tuple)) and len(cell) == 3:
                self._overrides[pane_id] = (int(cell[0]), int(cell[1]), int(cell[2]))

    def to_prefs(self) -> dict[str, Any]:
        """导出可写进 ``config.yaml`` 的 ``ui.dashboard.panes`` 的偏好片段。

        只写**偏离默认**的项：以前把所有 pane 的 cell 都写回去，等于每次退出看板
        都用旧坐标把当时的尴尬布局钉死在配置里 —— 之后默认布局怎么改，用户都
        看不到（真机上「告警还是独占一行」就是这么复发的）。
        """
        panes: dict[str, dict[str, Any]] = {}
        for spec in self.all():
            entry: dict[str, Any] = {}
            cell = self._overrides.get(spec.id)
            if cell is not None and cell != DEFAULT_CELLS.get(spec.id):
                entry["cell"] = list(cell)
            # 偏离的是 spec.enabled_by_default（overview pane 默认关），不是写死 True
            if self._enabled.get(spec.id, spec.enabled_by_default) != spec.enabled_by_default:
                entry["enabled"] = bool(self._enabled.get(spec.id, spec.enabled_by_default))
            if entry:
                panes[spec.id] = entry
        return {"panes": panes}

    # ---- 布局 ----

    def plan_layout(self, *, width: int, min_columns: int = 1) -> Layout:
        """按终端宽度计算布局，装不下的 pane 收进 :attr:`Layout.hidden`。

        规则：先取 ``default_layout``（或偏好覆盖）里的网格；若终端明显偏窄，按列权重
        从右往左砍掉 pane，保证留下的每个 pane 至少有 ``min_width``。宁可少显示几个窗口，
        也不要把每个窗口挤成 10 列——那样谁都读不了。
        """
        cells: list[LayoutCell] = []
        hidden: list[str] = []
        for spec in self.enabled():
            column, row, weight = self._overrides.get(
                spec.id, DEFAULT_CELLS.get(spec.id, (0, 0, 1))
            )
            cells.append(LayoutCell(spec.id, column, row, max(1, weight)))

        if not cells:
            return Layout(cells=[], columns=min_columns, hidden=[s.id for s in self.all()])

        columns = max(c.column for c in cells) + 1
        keep: list[LayoutCell] = []
        for row_cells in _group_rows(cells):
            row_weight = sum(max(1, c.weight) for c in row_cells)
            room = max(1, width - (len(row_cells) - 1) * 3)
            # 该行放不下所有 pane：按权重降序保留，直到宽度用尽
            if row_weight and room / max(row_weight, 1) < 22:
                ordered = sorted(row_cells, key=lambda c: -c.weight)
                budget = room
                remaining_weight = row_weight
                accepted: list[LayoutCell] = []
                for cell in ordered:
                    # 按“剩余候选的权重”分预算；用整行权重会把后面的 pane 挤到不合格，
                    # 导致宽终端上白白少开一个窗口。
                    share = budget * max(1, cell.weight) / max(1, remaining_weight)
                    if spec_min_width(self._panes.get(cell.pane_id)) <= share or not accepted:
                        accepted.append(cell)
                        budget -= share
                    remaining_weight -= max(1, cell.weight)
                hidden.extend(c.pane_id for c in row_cells if c not in accepted)
                keep.extend(accepted)
            else:
                keep.extend(row_cells)

        return Layout(cells=keep, columns=max(columns, min_columns), hidden=hidden)


# ---- 模块级辅助 ----


def _group_rows(cells: Iterable[LayoutCell]) -> list[list[LayoutCell]]:
    by_row: dict[int, list[LayoutCell]] = {}
    for cell in cells:
        by_row.setdefault(cell.row, []).append(cell)
    return [by_row[row] for row in sorted(by_row)]


def spec_min_width(spec: PaneSpec | None) -> int:
    return spec.min_width if spec is not None else 20


_registry: PaneRegistry | None = None


def get_registry() -> PaneRegistry:
    """进程级注册表单例（首次调用时装配内置 pane）。"""
    global _registry
    if _registry is None:
        _registry = PaneRegistry()
        try:  # 延迟导入：渲染层可选依赖缺失时注册表仍可用
            from .panes import register_default_panes

            register_default_panes(_registry)
        except Exception as exc:  # noqa: BLE001 - 单个 pane 坏掉不该拖垮看板
            logger.warning("default panes failed to register: %s", exc)
    return _registry


def reset_registry() -> None:
    global _registry
    _registry = None
