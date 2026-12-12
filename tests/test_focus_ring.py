"""焦点环：Tab 循环、数字直达、隐藏后焦点不悬空。"""

from __future__ import annotations

import pytest

from sgl_cli.ui.dashboard.focus import FocusRing


def test_empty_ring_is_safe():
    ring = FocusRing()
    assert ring.current is None
    assert ring.order == []
    assert len(ring) == 0
    assert ring.next() is None
    assert ring.prev() is None
    assert ring.jump(0) is None
    assert ring.focus("nope") is False
    assert ring.is_focused("nope") is False
    assert "nope" not in ring


def test_set_order_focuses_first():
    ring = FocusRing(["a", "b", "c"])
    assert ring.order == ["a", "b", "c"]
    assert ring.current == "a"
    assert ring.index == 0
    assert ring.is_focused("a")


def test_next_wraps_around():
    ring = FocusRing(["a", "b", "c"])
    assert ring.next() == "b"
    assert ring.next() == "c"
    assert ring.next() == "a"  # 回绕
    assert ring.next(2) == "c"
    assert ring.prev() == "b"


def test_jump_clamps_to_edges():
    """数字键越界时夹到边界，比“按了没反应”友好。"""
    ring = FocusRing(["a", "b", "c"])
    assert ring.jump(2) == "c"
    assert ring.current == "c"
    assert ring.jump(9) == "c"
    assert ring.jump(-1) == "a"
    assert ring.jump(1) == "b"


def test_focus_unknown_pane_is_noop():
    ring = FocusRing(["a", "b"])
    assert ring.focus("zzz") is False
    assert ring.current == "a"


def test_set_order_keeps_current_when_still_present():
    ring = FocusRing(["a", "b", "c"])
    ring.focus("b")
    ring.set_order(["c", "b", "a"])
    assert ring.current == "b"
    assert ring.order == ["c", "b", "a"]


def test_set_order_keeps_position_when_current_disappears():
    """焦点 pane 被隐藏时，焦点留在同一列位上接管的 pane，而不是跳回开头。"""
    ring = FocusRing(["a", "b", "c"])
    ring.focus("c")
    ring.set_order(["a", "b"])  # c 被隐藏
    assert ring.current == "b"  # 索引夹到新末尾
    ring.set_order([])
    assert ring.current is None


def test_remove_reassigns_focus():
    ring = FocusRing(["a", "b", "c"])
    ring.focus("b")
    ring.remove("b")
    assert "b" not in ring
    assert ring.current in {"a", "c"}
    # 删完仍然自洽
    ring.remove(ring.current or "a")
    assert len(ring) == 1


def test_duplicate_ids_are_deduped():
    ring = FocusRing(["a", "a", "b"])
    assert ring.order == ["a", "b"]


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_next_prev_are_inverse(steps: int):
    ring = FocusRing(["a", "b", "c", "d"])
    ring.next(steps)
    ring.prev(steps)
    assert ring.current == "a"
