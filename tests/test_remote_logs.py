"""远端句柄的日志尾读 + 日志窗口的空态提示。

这些用例存在的理由：SGLang **没有** ``/logs`` 接口（``http_server.py`` 里只有
``/health`` ``/health_generate`` ``/server_info`` ``/metrics`` 这类），所以连“别人起的
服务端”时日志只能尾读文件。以前这段链路根本没接上：远端句柄的 ``logs`` 是个没人填
的空缓冲，日志窗口永远空着却一声不吭 —— 看上去像“没流量”，而不是“没接日志”。
"""

from __future__ import annotations

from types import SimpleNamespace

from sgl_cli.server.logs import LogBuffer
from sgl_cli.server.remote import RemoteServerHandle
from sgl_cli.ui.dashboard.pane import RenderContext
from sgl_cli.ui.dashboard.panes.logs import render_logs


def render_text(renderable) -> str:
    """把 rich 可渲染物打成纯文本（与 tests/test_panes.py 同一招）。"""
    from rich.console import Console

    console = Console(width=60, force_terminal=False, color_system=None)
    with console.capture() as capture:
        console.print(renderable, end="")
    return capture.get()


def _handle(tmp_path, **kwargs) -> RemoteServerHandle:
    """不联网的远端句柄：只测尾读，不测 HTTP。"""
    return RemoteServerHandle(base_url="http://127.0.0.1:1", log_file=tmp_path / "e.log", **kwargs)


def test_pump_reads_only_new_lines(tmp_path):
    log = tmp_path / "e.log"
    log.write_text("line one\nline two\n", encoding="utf-8")
    handle = _handle(tmp_path)

    handle._pump_log_file()
    assert [e.raw for e in handle.logs.tail(10)] == ["line one", "line two"]

    # 再来一帧：没有新字节就不该重复入队（重复会让日志窗口越刷越乱）
    with log.open("a", encoding="utf-8") as fh:
        fh.write("line three\n")
    handle._pump_log_file()
    assert [e.raw for e in handle.logs.tail(10)] == ["line one", "line two", "line three"]
    handle._pump_log_file()
    assert len(handle.logs) == 3
    assert handle.log_error is None


def test_pump_rewinds_when_log_rotated(tmp_path):
    """轮转把文件截短了：必须从 0 重来，否则偏移量永远停在文件尾之后。"""
    log = tmp_path / "e.log"
    log.write_text("".join(f"old {i}\n" for i in range(20)), encoding="utf-8")
    handle = _handle(tmp_path)
    handle._pump_log_file()
    assert len(handle.logs) == 20

    log.write_text("fresh after rotation\n", encoding="utf-8")
    handle._pump_log_file()
    assert handle.logs.tail(1)[0].raw == "fresh after rotation"


def test_pump_records_error_without_raising(tmp_path):
    """读不了只该影响日志窗口，不能让整帧遥测崩掉。"""
    handle = RemoteServerHandle(base_url="http://127.0.0.1:1", log_file=tmp_path)  # 是个目录
    handle._pump_log_file()  # 不抛异常
    assert handle.log_error and "Is a directory" in handle.log_error
    assert len(handle.logs) == 0


def test_pump_skips_when_no_log_file():
    handle = RemoteServerHandle(base_url="http://127.0.0.1:1")
    assert handle.log_file is None
    handle._pump_log_file()  # 不该炸
    assert len(handle.logs) == 0


def _ctx(handle):
    return RenderContext(width=58, height=20, frame_data={}, handle=handle, prefs={})


def test_logs_pane_tells_you_to_pass_logs_path():
    """远端句柄没给路径时不能只说“等待数据”，要给出可执行的下一步。"""
    handle = SimpleNamespace(logs=LogBuffer(), log_file=None, log_error=None)
    rendered = render_text(render_logs(_ctx(handle)))
    assert "--logs-path" in rendered


def test_logs_pane_shows_tail_error():
    handle = SimpleNamespace(logs=LogBuffer(), log_file="/tmp/x.log", log_error="Permission denied")
    rendered = render_text(render_logs(_ctx(handle)))
    assert "Permission denied" in rendered


def test_logs_pane_keeps_quiet_when_it_has_data():
    """有日得时不要把提示语混进去，否则真实日志看起来像出错。"""
    buffer = LogBuffer()
    buffer.append_raw("Decode batch #1: #new-token 64")
    handle = SimpleNamespace(logs=buffer, log_file=None, log_error=None)
    rendered = render_text(render_logs(_ctx(handle)))
    assert "#new-token" in rendered
    assert "--logs-path" not in rendered
