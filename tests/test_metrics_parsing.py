"""指标解析对齐 sglang 真实实现。

这些文本是从 sglang 源码（``srt/observability/metrics_collector.py``、
``entrypoints/v1_loads.py``、``scheduler_components/load_inquirer.py``）抄出来的
真实形状。之前冒烟脚本直接塞假 ``PrometheusSample``，绕过了文本解析器，结果
``_interesting()`` 用全名精确匹配把整个直方图族（``_sum``/``_count``/``_bucket``）
过滤掉了，延迟面板在线上永远是空 —— 所以这里必须喂真文本，不能喂构造好的对象。
"""

from __future__ import annotations

import pytest

from sgl_cli.metrics.snapshot import LoadSnapshot, PrometheusSample
from sgl_cli.metrics.sources import PrometheusSource, parse_prometheus_text
from sgl_cli.server.client import ServerUnavailable

# 真实 /metrics 片段：包含 HELP/TYPE 注释、NaN、多标签、直方图三件套
METRICS_TEXT = """\
# HELP sglang:num_running_reqs Number of running requests
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{model_name="Qwen2.5-7B-Instruct",tp_rank="0"} 7.0
sglang:num_queue_reqs{model_name="Qwen2.5-7B-Instruct"} 3.0
# 开了 --enable-priority-scheduling 后，sglang 会把 QueueCount 的分档另写成
# priority="<int>" 序列（metrics_collector._log_gauge_queue_count）。
# 家族求和必须把它们剔掉，否则总量从 3 变成 5。
sglang:num_queue_reqs{model_name="Qwen2.5-7B-Instruct",priority="1"} 2.0
sglang:num_grammar_queue_reqs 1.0
sglang:num_paused_reqs 0.0
sglang:num_streaming_sessions 5.0
sglang:token_usage 0.42
sglang:full_token_usage 0.31
sglang:cache_hit_rate 0.66
sglang:num_used_tokens 12800.0
sglang:gen_throughput 132.5
sglang:prompt_tokens_total{model_name="Qwen2.5-7B-Instruct"} 900001.0
sglang:generation_tokens_total{model_name="Qwen2.5-7B-Instruct"} 450002.0
sglang:num_retracted_requests_total 4.0
sglang:time_to_first_token_seconds_sum 6.0
sglang:time_to_first_token_seconds_count 12.0
sglang:time_to_first_token_seconds_bucket{le="0.1"} 2.0
sglang:time_to_first_token_seconds_bucket{le="0.5"} 8.0
sglang:time_to_first_token_seconds_bucket{le="+Inf"} 12.0
sglang:e2e_request_latency_seconds_sum 25.0
sglang:e2e_request_latency_seconds_count 13.0
sglang:e2e_request_latency_seconds_bucket{le="0.1"} 0.0
sglang:e2e_request_latency_seconds_bucket{le="0.5"} 4.0
sglang:e2e_request_latency_seconds_bucket{le="1"} 9.0
sglang:e2e_request_latency_seconds_bucket{le="2.5"} 12.0
sglang:e2e_request_latency_seconds_bucket{le="+Inf"} 13.0
sglang:queue_time_seconds_sum 1.5
sglang:queue_time_seconds_count 13.0
sglang:per_stage_req_latency_seconds_sum{stage="prefill"} 3.0
nan_metric NaN
broken_line_without_value
sglang:num_waiting_reqs 99.0
"""


class _FakeClient:
    """只实现 ``metrics_text()`` 的最小客户端。

    ``raise_error`` 只抛一次 —— 瞬断后下一拍就该恢复正常，这本身就是要测的行为。
    """

    def __init__(self, text: str = METRICS_TEXT, *, raise_error: Exception | None = None) -> None:
        self.text = text
        self.raise_error = raise_error
        self.calls = 0

    def metrics_text(self) -> str:
        self.calls += 1
        if self.raise_error is not None:
            error, self.raise_error = self.raise_error, None
            raise error
        return self.text


def _fetch(**kwargs: object) -> PrometheusSample:
    return PrometheusSource(_FakeClient(**kwargs)).fetch()  # type: ignore[arg-type]


# ---- 直方图族：这是回归重点 ----


def test_histogram_family_survives_parsing() -> None:
    """``_sum``/``_count``/``_bucket`` 必须被收下，否则延迟面板永远空。"""
    parsed = parse_prometheus_text(METRICS_TEXT)

    assert "sglang:time_to_first_token_seconds_sum" in parsed
    assert "sglang:time_to_first_token_seconds_count" in parsed
    assert "sglang:e2e_request_latency_seconds_bucket" in parsed
    assert "sglang:per_stage_req_latency_seconds_sum" in parsed


def test_latency_means_come_from_sum_and_count() -> None:
    sample = _fetch()

    assert sample.prompt_latency_sum == pytest.approx(6.0)
    assert sample.prompt_latency_count == pytest.approx(12.0)
    assert sample.e2e_latency_sum == pytest.approx(25.0)
    assert sample.queue_latency_count == pytest.approx(13.0)


def test_percentile_from_real_buckets() -> None:
    sample = _fetch()
    buckets = sample.histogram_counts["sglang:e2e_request_latency_seconds"]

    # ``+Inf`` 不进累积分布（否则分位数会被顶到无穷），总数取最后一个有限档 = 12
    assert float("inf") not in buckets
    assert buckets[1.0] == pytest.approx(9.0)
    # p50：target=6 落在 (0.5, 1] → 0.5 + 0.5 * (6-4)/(9-4)
    assert sample.percentile("sglang:e2e_request_latency_seconds", 0.5) == pytest.approx(0.7)
    # p90：target=10.8 落在 (1, 2.5] → 1 + 1.5 * (10.8-9)/(12-9)
    assert sample.percentile("sglang:e2e_request_latency_seconds", 0.9) == pytest.approx(1.9)


def test_percentile_without_buckets_is_none() -> None:
    assert PrometheusSample().percentile("sglang:e2e_request_latency_seconds", 0.5) is None


# ---- 计数器与仪表 ----


def test_counters_and_gauges_are_classified() -> None:
    sample = _fetch()

    assert sample.counters["sglang:prompt_tokens_total"] == pytest.approx(900001.0)
    assert sample.counters["sglang:num_retracted_requests_total"] == pytest.approx(4.0)
    assert sample.gauges["sglang:num_running_reqs"] == pytest.approx(7.0)
    assert sample.gauges["sglang:token_usage"] == pytest.approx(0.42)
    assert sample.gauges["sglang:cache_hit_rate"] == pytest.approx(0.66)
    # QueueCount 的总量只算默认标签那条，分优先级序列不参与
    assert sample.gauges["sglang:num_queue_reqs"] == pytest.approx(3.0)
    assert sample.gauges["sglang:num_grammar_queue_reqs"] == pytest.approx(1.0)
    assert not sample.degraded


def test_multi_label_series_are_summed() -> None:
    text = 'sglang:num_running_reqs{tp_rank="0"} 3.0\nsglang:num_running_reqs{tp_rank="1"} 4.0\n'
    sample = _fetch(text=text)  # type: ignore[arg-type]

    assert sample.gauges["sglang:num_running_reqs"] == pytest.approx(7.0)


def test_junk_lines_are_ignored() -> None:
    sample = _fetch()

    assert "nan_metric" not in sample.gauges
    assert "broken_line_without_value" not in sample.gauges
    assert not sample.is_empty


def test_invented_metric_names_are_not_pretended() -> None:
    """sglang 没有这些指标；等待队列走 ``/v1/loads``，不在这里假装能拿到。"""
    sample = _fetch()

    assert "sglang:num_waiting_reqs" not in sample.gauges
    assert "sglang:kv_unfinished_req_tokens" not in sample.gauges
    assert "sglang:num_pages_used" not in sample.gauges


# ---- 故障路径 ----


def test_metrics_disabled_short_circuits_without_request() -> None:
    client = _FakeClient()
    source = PrometheusSource(client, enabled_hint=False)  # type: ignore[arg-type]

    sample = source.fetch()

    assert sample.degraded and client.calls == 0
    assert "--enable-metrics" in (sample.error or "")


def test_transient_error_retries_instead_of_giving_up() -> None:
    """一次抽风不能永久关掉 ``/metrics``，否则服务恢复后看板还是空。"""
    source = PrometheusSource(_FakeClient(raise_error=OSError("connection refused")))  # type: ignore[arg-type]

    sample = source.fetch()

    assert sample.degraded
    assert "connection refused" in (sample.error or "")
    assert not source.unavailable
    assert source.fetch().gauges  # 下一拍重试就恢复了


def test_server_unavailable_permanently_disables_metrics() -> None:
    """明确不可达（比如根本没开 --enable-metrics）时短路，不再每拍撞墙。"""
    client = _FakeClient(raise_error=ServerUnavailable("http://x/metrics", "connection refused"))
    source = PrometheusSource(client)  # type: ignore[arg-type]

    assert source.fetch().degraded
    assert source.unavailable

    calls = client.calls
    assert source.fetch().degraded
    assert client.calls == calls  # 已短路，不再发请求


# ---- /v1/loads 载荷形状 ----


def test_loads_payload_uses_sglang_shape() -> None:
    """按 sglang ``srt/managers/load_snapshot.py`` 的 LoadSnapshot 真字段造包。

    以前这里写过 num_queue_reqs / num_streaming_sessions 等只有 /metrics 才有的
    名字，测试跟着假契约走，产品代码就永远发不出那几个窗口。
    """
    payload = {
        "timestamp": 1765000000.0,
        "version": "0.4.6",
        "accelerator": "cuda",
        "num_accelerators": 2,
        "process_start_time": 1765000000.0,
        "loads": [
            {
                # msgspec ``omit_defaults=True``：值为 0 的字段 sglang 直接不发，
                # 所以缺键是常态，解析必须当 None 而不是 0 处理
                "timestamp": 1765000000.0,
                "dp_rank": 0,
                "num_running_reqs": 7,
                "num_waiting_reqs": 2,
                "num_unreceived_reqs": 4,
                "num_used_tokens": 48000,
                "num_total_tokens": 51000,
                "max_total_num_tokens": 180000,
                "max_running_requests": 64,
                "token_usage": 0.42,
                "gen_throughput": 421.5,
                "cache_hit_rate": 0.31,
                "utilization": 0.88,
                "memory": {
                    "weight_gb": 14.2,
                    "kv_cache_gb": 9.1,
                    "graph_gb": 0.7,
                    "token_capacity": 180000.0,
                },
                "queues": {"waiting": 3, "grammar": 1, "retracted": 2, "prealloc_ready": 5},
            }
        ],
    }

    snap = LoadSnapshot.from_payload(payload, source="loads")

    assert snap.num_running_reqs == 7
    assert snap.num_waiting_reqs == 2
    assert snap.num_unreceived_reqs == 4
    assert snap.num_used_tokens == 48000
    # /v1/loads 没有 num_queue_reqs，等待队列在 queues.waiting —— 两边归一个字段
    assert snap.num_queue_reqs == 3
    assert snap.num_grammar_queue_reqs == 1
    assert snap.queues["retracted"] == 2
    assert snap.queues["prealloc_ready"] == 5
    # 引擎自报的瞬时口径（差分之外的第二个口径，对得上才说明我们的算式没偏）
    assert snap.gen_throughput == pytest.approx(421.5)
    assert snap.cache_hit_rate == pytest.approx(0.31)
    assert snap.scheduler_utilization == pytest.approx(0.88)
    assert snap.token_usage == pytest.approx(0.42)
    assert snap.memory["kv_cache_gb"] == pytest.approx(9.1)
    # 容量真字段是顶层 max_total_num_tokens（memory.token_capacity 作兑底）
    assert snap.max_total_tokens == 180000
    assert snap.max_running_requests == 64


def test_loads_payload_tolerates_missing_fields() -> None:
    snap = LoadSnapshot.from_payload({"loads": [{"num_running_reqs": 1}]})

    assert snap.num_running_reqs == 1
    assert snap.max_total_tokens is None
    assert snap.memory == {}


def test_loads_payload_accepts_bare_item_without_loads_key() -> None:
    snap = LoadSnapshot.from_payload({"num_running_reqs": 2, "token_usage": 0.1})

    assert snap.num_running_reqs == 2
    assert snap.token_usage == pytest.approx(0.1)


# --------------------------------------------------------------------------- 派生速率
# /metrics 只给累积量，吞吐必须两帧差分、延迟均值优先用窗口增量。这两个字段以前
# 在整个 src/ 里没人赋值（面板永远显示「—」），所以单独用确定性时钟锁住行为。


class _Clock:
    """可推进的假时钟，让"隔了 4 秒"变成可断言的常量。"""

    def __init__(self, start: float = 0.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _ScriptedClient:
    """按帧返回预先准备好的 /metrics 文本；只剩一条时反复返回它。"""

    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)
        self.calls = 0

    def metrics_text(self) -> str:
        self.calls += 1
        if len(self._texts) > 1:
            return self._texts.pop(0)
        return self._texts[0]


def _metrics_text(
    *,
    prompt_tokens: float,
    generation_tokens: float,
    requests: float,
    ttft_sum: float,
    ttft_count: float,
) -> str:
    """最小可用的 ``/metrics`` 文本，累积量全部由参数给定。"""
    return "\n".join(
        [
            f"sglang:prompt_tokens_total {prompt_tokens}",
            f"sglang:generation_tokens_total {generation_tokens}",
            f"sglang:num_requests_total {requests}",
            f"sglang:time_to_first_token_seconds_sum {ttft_sum}",
            f"sglang:time_to_first_token_seconds_count {ttft_count}",
        ]
    )


def _frame(
    prompt_tokens: float,
    generation_tokens: float,
    requests: float,
    ttft_sum: float,
    ttft_count: float,
) -> str:
    return _metrics_text(
        prompt_tokens=prompt_tokens,
        generation_tokens=generation_tokens,
        requests=requests,
        ttft_sum=ttft_sum,
        ttft_count=ttft_count,
    )


def _rate_source(texts: list[str], clock: _Clock) -> PrometheusSource:
    """构造带脚本化 /metrics 与假时钟的采集源（假客户端只实现 metrics_text）。"""
    return PrometheusSource(_ScriptedClient(texts), clock=clock)  # type: ignore[arg-type]


def test_first_frame_reports_no_throughput() -> None:
    """没有上一帧就没有差值，吞吐留 None 让面板显示「—」，不编造数字。"""
    source = _rate_source([_frame(1000, 500, 10, 4.0, 10)], _Clock(0.0))

    first = source.fetch()

    assert first.prompt_throughput is None
    assert first.generation_throughput is None
    assert first.request_throughput is None
    # 延迟均值有 lifetime 兜底，首帧就该有数
    assert first.prompt_latency_avg == pytest.approx(0.4)


def test_throughput_is_the_counter_delta_per_second() -> None:
    """两帧之间 4 秒：Δtokens/Δt 就是面板上的 tok/s。"""
    clock = _Clock(0.0)
    source = _rate_source([_frame(1000, 500, 10, 4.0, 10), _frame(4000, 1700, 18, 9.0, 18)], clock)
    source.fetch()
    clock.advance(4.0)

    second = source.fetch()

    assert second.prompt_throughput == pytest.approx(750.0)
    assert second.generation_throughput == pytest.approx(300.0)
    assert second.request_throughput == pytest.approx(2.0)


def test_latency_avg_prefers_window_over_lifetime() -> None:
    """窗口内增量算出的均值更能反映"现在有多慢"，要压过 lifetime 均值。"""
    clock = _Clock(0.0)
    source = _rate_source([_frame(1000, 500, 10, 4.0, 10), _frame(4000, 1700, 18, 9.0, 18)], clock)
    source.fetch()
    clock.advance(4.0)

    second = source.fetch()

    # 窗口 Δsum/Δcount = 5/8 = 0.625；lifetime 会是 9/18 = 0.5
    assert second.prompt_latency_avg == pytest.approx(0.625)


def test_latency_avg_falls_back_to_lifetime_without_new_requests() -> None:
    """窗口内没有新请求时退回 lifetime，别让延迟窗口空着。"""
    clock = _Clock(0.0)
    frame = _frame(1000, 500, 10, 4.0, 10)
    source = _rate_source([frame, frame], clock)
    source.fetch()
    clock.advance(5.0)

    second = source.fetch()

    assert second.request_throughput == pytest.approx(0.0)
    assert second.prompt_latency_avg == pytest.approx(0.4)


def test_counter_reset_after_restart_yields_no_throughput() -> None:
    """服务重启会让累积计数回绕，此时算出来的是负数，必须当没有数据。"""
    clock = _Clock(0.0)
    source = _rate_source([_frame(9000, 5000, 90, 40.0, 90), _frame(100, 50, 2, 0.4, 2)], clock)
    source.fetch()
    clock.advance(2.0)

    second = source.fetch()

    assert second.prompt_throughput is None
    assert second.generation_throughput is None
    assert second.request_throughput is None


# ------------------------------------------------- 事件窗口 vs 增量 drain


def _batch_line(seq: int) -> str:
    return (
        f"[2026-12-10 03:15:{seq:02d} TP0] Prefill batch. #new-seq: 2, "
        f"#new-token: {256 + seq}, #cached-token: 64, token usage: 0.42, "
        f"#running-req: 5, #queue-req: 1"
    )


def test_recent_events_survives_quiet_frames():
    """调度窗口靠的是窗口，不是 drain。

    ``drain()`` 只给游标之后的增量：引擎安静一帧就交空列表，看板会在「有负载」
    和「idle」之间跳。``recent_events()`` 必须把前几帧的批次留着。
    """
    from sgl_cli.metrics.sources import LogSource
    from sgl_cli.server.logs import LogBuffer

    buffer = LogBuffer()
    for i in range(6):
        buffer.append_raw(_batch_line(i))
    source = LogSource(buffer)

    first = source.drain()
    assert len(first) == 6
    assert source.drain() == []  # 本帧无新行：增量口径下就是“空”

    window = source.recent_events()
    assert len(window) == 6
    assert [e.kind for e in window] == ["batch"] * 6

    buffer.append_raw(_batch_line(9))
    source.drain()
    assert len(source.recent_events()) == 7


def test_recent_events_is_bounded():
    """窗口得有上限：每帧都往 rich 里塞几千个事件会把重绘拖慢。"""
    from sgl_cli.metrics.sources import LogSource
    from sgl_cli.server.logs import LogBuffer

    buffer = LogBuffer()
    for i in range(300):
        buffer.append_raw(_batch_line(i % 60))
    source = LogSource(buffer)
    source.drain()

    assert len(source.recent_events(limit=50)) == 50
    assert len(source.recent_events()) <= 120


# ------------------------------------------------- 真机日志形状（sglang 1.0.1.dev55182）


def test_real_decode_batch_line_carries_batch_tokens() -> None:
    """真机 decode 行是 ``#full token:``（整批 KV token），不是旧的 ``#token``。

    只认旧键时 ``SessionTracker`` 拿不到 token 数，会话窗口的 tok 列在真机上
    永远是「—」—— 用户点名过。
    """
    from sgl_cli.metrics.log_parser import parse_batch_line

    line = (
        "[2026-12-11 17:48:57 PID59009] Decode batch, #running-req: 1, "
        "#full token: 67328, full token usage: 0.06, mamba num: 4, mamba usage: 0.80, "
        "cuda graph: True, gen throughput (token/s): 78.93, #queue-req: 0"
    )
    event = parse_batch_line(line)
    assert event is not None
    assert event["phase"] == "decode"
    assert event["fields"]["batch_tokens"] == 67328
    assert event["fields"]["num_running_reqs"] == 1
    assert event["fields"]["generation_throughput"] == 78.93


def test_real_prefill_batch_line_parses_tokens_and_throughput() -> None:
    """真机 prefill 行带 ``#new-token`` / ``input throughput``，且用逗号收尾。"""
    from sgl_cli.metrics.log_parser import parse_batch_line

    line = (
        "[2026-12-11 17:50:32 PID59009] Prefill batch, #new-seq: 1, #new-token: 1, "
        "#cached-token: 0, full token usage: 0.00, mamba usage: 0.00, #running-req: 0, "
        "#queue-req: 0, #pending-token: 0, cuda graph: True, input throughput (token/s): 0.99"
    )
    event = parse_batch_line(line)
    assert event is not None
    assert event["phase"] == "prefill"
    assert event["fields"]["new_tokens"] == 1
    assert event["fields"]["prompt_throughput"] == 0.99
    # 没有整批 token 字段时不要瞎填：prefill 不该覆盖会话行里的估计值
    assert "batch_tokens" not in event["fields"]


def test_session_tracker_averages_batch_tokens_per_running_row() -> None:
    """整批 KV token 按 running 数平均到每一行，并统一刷新相位。"""
    from sgl_cli.metrics.session import SessionTracker
    from sgl_cli.metrics.snapshot import EngineLogEvent

    tracker = SessionTracker()
    snapshot = LoadSnapshot(num_running_reqs=3)
    tracker.update(snapshot=snapshot)
    assert len(tracker.rows()) == 3

    decode = EngineLogEvent(
        timestamp=0.0,
        kind="batch",
        phase="decode",
        fields={"num_running_reqs": 3, "batch_tokens": 900},
    )
    tracker.update(snapshot=snapshot, events=[decode])
    rows = tracker.rows()
    assert {row.tokens_est for row in rows} == {300}
    assert {row.phase for row in rows} == {"decode"}

    # prefill 行没有整批 token：相位更新，估计值原样保留（不能被清成 None）
    prefill = EngineLogEvent(
        timestamp=1.0,
        kind="batch",
        phase="prefill",
        fields={"num_running_reqs": 3, "new_tokens": 512},
    )
    tracker.update(snapshot=snapshot, events=[prefill])
    rows = tracker.rows()
    assert {row.tokens_est for row in rows} == {300}
    assert {row.phase for row in rows} == {"prefill"}


def test_session_tracker_include_idle_keeps_finished_rows() -> None:
    """running 归零后行转 idle：默认 rows() 丢弃，include_idle 保留给最近请求。"""
    from sgl_cli.metrics.session import SessionTracker

    tracker = SessionTracker()
    tracker.update(snapshot=LoadSnapshot(num_running_reqs=1))
    tracker.update(snapshot=LoadSnapshot(num_running_reqs=0))
    assert tracker.rows() == []
    idle = tracker.rows(include_idle=True)
    assert len(idle) == 1
    assert idle[0].state == "idle"
