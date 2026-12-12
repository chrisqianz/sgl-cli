"""窗口契约：``render(ctx)`` 必须返回**单个**可进 Panel 的 renderable。

真机看板崩过一次：alerts 窗口 ``return title_text(...), body`` 返回了裸元组 ——
``app.py`` 把 pane 返回值直接塞进 ``Panel``，rich 到 measure 阶段才炸
``NotRenderableError``，而看板从来没有一条测试把窗口真渲染过，这就是它活到真机的原因。
这里让注册表里每个窗口在「已停止 / 运行中」两种上下文下都过一遍崩溃点（Panel 测量）。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from rich.console import Console
from rich.measure import Measurement
from rich.panel import Panel

from sgl_cli.ui.dashboard.pane import RenderContext
from sgl_cli.ui.dashboard.panes import _SPECS


def _running_ctx() -> RenderContext:
    """运行中的最小一帧：数据字段故意给全零，逼每条规则走到「一切正常」分支。"""
    loads = SimpleNamespace(
        num_running_reqs=0,
        num_queue_reqs=0,
        token_usage=0.0,
        degraded=False,
        error=None,
    )
    handle = SimpleNamespace(
        base_url="http://127.0.0.1:30000",
        model_path="/models/x",
        sessions=None,
        logs=None,
    )
    return RenderContext(
        frame=1,
        now=100.0,
        handle=handle,
        frame_data={"loads": loads, "gpu": SimpleNamespace(devices=[])},
    )


def _stopped_ctx() -> RenderContext:
    return RenderContext(frame=1, now=100.0, handle=None)


@pytest.mark.parametrize(
    "pane_id, render",
    [(spec[0], spec[2]) for spec in _SPECS],
    ids=[spec[0] for spec in _SPECS],
)
def test_every_pane_renders_into_a_panel(pane_id: str, render) -> None:
    """内容好不好看是窗口自己的事；这里钉的是「返回值是合法 renderable」这条契约。

    元组在 ``Panel(x)`` 构造时不报错、测量时才炸 —— 所以断言必须走到
    ``Measurement.get``，光 ``Panel(result)`` 不算数。
    """
    console = Console(width=80)
    for ctx in (_stopped_ctx(), _running_ctx()):
        result = render(ctx)
        assert not isinstance(result, tuple), f"{pane_id} 返回裸元组，Panel 会在测量阶段崩"
        Measurement.get(console, console.options, Panel(result))
