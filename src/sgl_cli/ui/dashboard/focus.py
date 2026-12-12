"""焦点环：在多窗口之间循环移动焦点。

单独成模块的理由是"边界行为"容易写错：pane 被隐藏后焦点该落到哪、只剩一个 pane 时、
一个都没显示时。这里全部收敛成可单测的纯状态机，``app.py`` 只管调 next/prev。
"""

from __future__ import annotations

from typing import Iterable


class FocusRing:
    """按给定顺序循环的焦点位置。

    与布局解耦：``set_order()`` 由布局计算结果驱动，因此切布局后 Tab 的移动方向
    仍然符合"从左到右、从上到下"的直觉。
    """

    def __init__(self, pane_ids: Iterable[str] = ()) -> None:
        self._order: list[str] = []
        self._index = 0
        self.set_order(pane_ids)

    # ---- 状态 ----

    @property
    def order(self) -> list[str]:
        return list(self._order)

    @property
    def current(self) -> str | None:
        """当前焦点 pane；没有任何 pane 时为 ``None``。"""
        if not self._order:
            return None
        return self._order[min(self._index, len(self._order) - 1)]

    @property
    def index(self) -> int:
        return self._index if self._order else 0

    def __len__(self) -> int:
        return len(self._order)

    def __contains__(self, pane_id: object) -> bool:
        return pane_id in self._order

    def is_focused(self, pane_id: str) -> bool:
        return self.current == pane_id

    # ---- 变更 ----

    def set_order(self, pane_ids: Iterable[str]) -> None:
        """重设顺序，尽量把焦点留在原来那个 pane 上。

        重绘/切布局会反复调用它；如果无脑回到 0，用户每次刷新都会丢焦点。
        """
        previous = self.current
        # 去重但保持首次出现顺序：重复 id 会让 Tab 在同一窗口上转两圈。
        order: list[str] = []
        for pid in pane_ids:
            if pid not in order:
                order.append(pid)
        self._order = order
        if not order:
            self._index = 0
            return
        if previous in order:
            self._index = order.index(previous)
        else:
            self._index = min(self._index, len(order) - 1)

    def focus(self, pane_id: str) -> bool:
        """直接把焦点给某个 pane；未知 id 返回 ``False`` 且不改状态。"""
        if pane_id not in self._order:
            return False
        self._index = self._order.index(pane_id)
        return True

    def jump(self, position: int) -> str | None:
        """按数字键 1..N 直达（越界时夹到边界，行为对用户更友好）。"""
        if not self._order:
            return None
        self._index = max(0, min(int(position), len(self._order) - 1))
        return self.current

    def next(self, steps: int = 1) -> str | None:
        if not self._order:
            return None
        self._index = (self._index + steps) % len(self._order)
        return self.current

    def prev(self, steps: int = 1) -> str | None:
        return self.next(-steps)

    def remove(self, pane_id: str) -> None:
        """pane 被隐藏时调用：把它移出环，焦点顺延到右侧。"""
        if pane_id not in self._order:
            return
        position = self._order.index(pane_id)
        self._order.pop(position)
        self._index = min(self._index, max(0, len(self._order) - 1))
