"""pane 注册表与布局计算。"""

from __future__ import annotations

import pytest

from sgl_cli.i18n import t
from sgl_cli.ui.dashboard.pane import REFRESH_FRAME, REFRESH_SLOW, PaneSpec
from sgl_cli.ui.dashboard.registry import Layout, LayoutCell, get_registry, reset_registry

# 故意写死：新增/删除一个窗口应该是一次“有意识”的改动，而不是静默漂过。
# 它挂了通常意味着有人改了 ``panes/__init__.py`` 的 ``_SPECS`` 却没告诉任何人。
EXPECTED_IDS = {
    "alerts",
    "session",
    "concurrency",
    "scheduler",
    "throughput",
    "latency",
    "kv_cache",
    "gpu",
    "logs",
    # overview 预设专属：注册但默认不启用（见 test_overview_panes_default_disabled）
    "overview_header",
    "decode",
    "prefill",
    "resources",
    "session_latency",
    "recent_requests",
}

# 默认启用集：overview 六个不算在内
DEFAULT_ENABLED_IDS = EXPECTED_IDS - {
    "overview_header",
    "decode",
    "prefill",
    "resources",
    "session_latency",
    "recent_requests",
}

OVERVIEW_IDS = EXPECTED_IDS - DEFAULT_ENABLED_IDS


def test_default_panes_are_registered(registry):
    assert set(registry.ids()) == EXPECTED_IDS
    assert len(registry) == len(EXPECTED_IDS)


def test_every_pane_has_title_and_group(registry):
    for spec in registry.all():
        assert spec.title(), f"{spec.id} 没有标题"
        assert spec.group in {"core", "perf", "infra", "ops"}
        assert spec.min_width >= 10
        assert spec.refresh in (REFRESH_FRAME, REFRESH_SLOW)


def test_pane_key_labels_exist_in_i18n(registry):
    """pane 快捷键提示走的 i18n 键必须真的存在，否则界面会直接露出 key。"""
    for spec in registry.all():
        for action in spec.actions():
            assert t(action.label_key) != action.label_key, (
                f"{spec.id} 的按键 {action.key} 缺文案 {action.label_key}"
            )


def test_all_enabled_by_default(registry):
    assert {s.id for s in registry.enabled()} == DEFAULT_ENABLED_IDS
    assert set(registry.disabled_ids()) == OVERVIEW_IDS


def test_overview_panes_default_disabled(registry):
    """overview pane 只在 ``--layout overview`` 时出现，不进默认网格。"""
    for pane_id in OVERVIEW_IDS:
        assert registry.is_enabled(pane_id) is False


def test_toggle_and_disable(registry):
    assert registry.toggle("gpu") is False
    assert registry.is_enabled("gpu") is False
    assert "gpu" not in {s.id for s in registry.enabled()}
    assert set(registry.disabled_ids()) == {"gpu"} | OVERVIEW_IDS

    assert registry.toggle("gpu") is True
    assert registry.is_enabled("gpu")

    registry.set_enabled("logs", False)
    assert registry.toggle("nope") is None
    assert registry.is_enabled("nope") is False


def test_enable_all_restores(registry):
    registry.set_enabled("gpu", False)
    registry.set_enabled("logs", False)
    registry.enable_all()
    assert set(registry.ids()) == {s.id for s in registry.enabled()}


def test_prefs_roundtrip(registry):
    registry.set_enabled("gpu", False)
    registry.toggle("latency")
    prefs = registry.to_prefs()

    reset_registry()
    fresh = get_registry()
    for spec in registry.all():
        fresh.register(spec, replace=True)
    fresh.apply_prefs(prefs)
    assert set(fresh.disabled_ids()) == set(registry.disabled_ids())


def test_apply_prefs_ignores_unknown_ids(registry):
    registry.apply_prefs({"disabled": ["does-not-exist"]})
    assert set(registry.disabled_ids()) == OVERVIEW_IDS


def test_plan_layout_wide_terminal(registry):
    layout = registry.plan_layout(width=200)
    assert isinstance(layout, Layout)
    assert {c.pane_id for c in layout.cells} == DEFAULT_ENABLED_IDS
    assert layout.hidden == []
    assert layout.order() == sorted(layout.order(), key=layout.order().index)  # 无重复
    assert len(layout.order()) == len(DEFAULT_ENABLED_IDS)


def test_plan_layout_rows_and_weights(registry):
    layout = registry.plan_layout(width=200)
    rows = layout.rows()
    assert rows, "至少有一行"
    for row in rows:
        assert [c.column for c in row] == sorted(c.column for c in row)
        weights = layout.column_weights(row)
        assert weights and all(w >= 1 for w in weights)
    # 每行的 pane 互不重复，且拼起来就是全部
    flat = [c.pane_id for row in rows for c in row]
    assert len(flat) == len(set(flat)) == len(DEFAULT_ENABLED_IDS)
    assert layout.cell("logs") is not None
    assert layout.cell("nope") is None


def test_plan_layout_narrow_hides_panes(registry):
    """窄终端宁可少开窗口，也不把每个窗口挤到读不了。"""
    layout = registry.plan_layout(width=24)
    assert layout.hidden, "极窄终端应当隐藏部分 pane"
    assert set(layout.hidden).isdisjoint({c.pane_id for c in layout.cells})
    assert len(layout.cells) < len(EXPECTED_IDS)


def test_plan_layout_all_disabled(registry):
    for pane_id in registry.ids():
        registry.set_enabled(pane_id, False)
    layout = registry.plan_layout(width=120)
    assert layout.cells == []
    assert set(layout.hidden) == EXPECTED_IDS
    assert layout.rows() == []


def test_plan_layout_wide_terminal_overview_enabled(registry):
    """overview 预设开齐后，宽终端上六个窗口各占预定格子且不隐藏。"""
    for pane_id in OVERVIEW_IDS:
        registry.set_enabled(pane_id, True)
    for pane_id in DEFAULT_ENABLED_IDS:
        registry.set_enabled(pane_id, False)
    layout = registry.plan_layout(width=200)
    assert {c.pane_id for c in layout.cells} == OVERVIEW_IDS
    assert layout.hidden == []
    assert layout.cell("overview_header").row == 0
    assert layout.cell("recent_requests").row == 3


def test_layout_to_dict_shape():
    layout = Layout(
        cells=[LayoutCell("logs", 0, 0, 2), LayoutCell("gpu", 1, 0, 1)],
        columns=2,
        hidden=["latency"],
    )
    data = layout.to_dict()
    assert data["columns"] == 2
    assert data["hidden"] == ["latency"]
    assert data["cells"][0] == {"pane": "logs", "col": 0, "row": 0, "weight": 2}


def test_register_replace_and_unregister(registry):
    def _render(_ctx):  # noqa: ANN001 - 测试用的哑渲染
        return "ok"

    spec = PaneSpec(id="tmp", title_key="pane.session", render=_render)
    registry.register(spec, replace=True)
    assert "tmp" in registry
    assert registry.must_get("tmp").id == "tmp"
    assert registry.unregister("tmp") is True
    assert registry.unregister("tmp") is False
    with pytest.raises(KeyError):
        registry.must_get("tmp")
