#!/usr/bin/env python3
"""假 sglang 服务端：给 sgl-cli 的端到端验证用，不装 sglang 也能跑看板。

形状全部照 sglang 真实实现写（``entrypoints/v1_loads.py``、
``scheduler_components/load_inquirer.py``、``observability/metrics_collector.py``），
数值随时间漂移，这样折线、移动窗口、速率差分这些代码路径才真的被走到。

用法::

    python scripts/fake_sglang_server.py --port 30000
    python scripts/fake_sglang_server.py --port 30000 --no-metrics   # 模拟没开 --enable-metrics

只监听 127.0.0.1，只提供只读端点，别拿去当代理使。
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

START = time.time()
MODEL = "Qwen2.5-7B-Instruct"
SERVE_METRICS = True
LOG_PATH: str | None = None  # --logs-path：引擎风格日志落盘位置
_TP_TAG = " TP0"


def _state() -> dict[str, float]:
    """随时间漂移的假状态。周期取不同素数，几条线才不会同步抖。

    字段名跟 sglang 对齐：``waiting`` 是 /v1/loads 的 ``queues.waiting``，
    ``queue`` 是 /metrics 的 ``num_queue_reqs``（两边口径一致，方便比对我们的
    归一逻辑对不对）。
    """
    t = time.time() - START
    return {
        "running": max(0, round(5 + 4 * math.sin(t / 7.0))),
        "queue": max(0, round(2 + 2 * math.sin(t / 3.1 + 1.0))),
        "waiting": max(0, round(1 + 2 * math.sin(t / 5.3 + 2.0))),
        # 已入队但还没递给 scheduler 的请求（只有 /v1/loads 有这个口径）
        "unreceived": max(0, round(1 + 1.5 * math.sin(t / 4.1))),
        "grammar": max(0, round(1 + math.sin(t / 8.3))),
        "paused": max(0, round(0.6 + 0.6 * math.sin(t / 12.7))),
        "prealloc": max(0, round(1 + math.sin(t / 6.1))),
        "token_usage": min(0.98, max(0.05, 0.45 + 0.3 * math.sin(t / 11.0))),
        "cache_hit_rate": min(0.99, max(0.1, 0.65 + 0.2 * math.sin(t / 6.7))),
        "utilization": min(0.99, max(0.02, 0.55 + 0.35 * math.sin(t / 9.1))),
        # 累计量：单调递增，速率差分才有意义
        "prompt_tokens": t * 900.0,
        "generation_tokens": t * 430.0,
        "requests": t * 2.2,
        "retracted": t / 120.0,
        "ttft_sum": t * 0.42,
        "ttft_count": t * 2.2,
        "e2e_sum": t * 1.9,
        "e2e_count": t * 2.2,
        "queue_sum": t * 0.11,
    }


def _loads_payload() -> bytes:
    """按 sglang ``srt/managers/load_snapshot.py`` 的 LoadSnapshot 真字段造包。

    几个容易编错的地方：等待队列在 ``queues`` 分节里（顶层没有
    ``num_queue_reqs``）；容量叫 ``max_total_num_tokens``；利用率叫 ``utilization``；
    真实实现用 msgspec ``omit_defaults=True``，值为 0 的字段直接不发。
    """
    s = _state()
    token_capacity = 180_000
    used_tokens = int(token_capacity * s["token_usage"])
    running = int(s["running"])
    queues = {
        "waiting": int(s["waiting"]),
        "grammar": int(s["grammar"]),
        "paused": int(s["paused"]),
        "retracted": int(s["retracted"] % 4),
        "prealloc_ready": int(s["prealloc"]),
    }
    item = {
        "timestamp": time.time(),
        "dp_rank": 0,
        "num_running_reqs": running,
        "num_waiting_reqs": int(s["waiting"]),
        "num_unreceived_reqs": int(s["unreceived"]),
        "num_grammar_queue_reqs": int(s["grammar"]),
        "num_used_tokens": used_tokens,
        "num_total_tokens": used_tokens + 1_200,
        "max_total_num_tokens": token_capacity,
        "max_running_requests": 64,
        "token_usage": round(s["token_usage"], 4),
        # 引擎自报的瞬时口径：用来对账我们的差分算式
        "gen_throughput": round(120 + 40 * math.sin(time.time() / 5.0), 2),
        "cache_hit_rate": round(s["cache_hit_rate"], 4),
        "utilization": round(s["utilization"], 4),
        "memory": {
            "weight_gb": 14.21,
            "kv_cache_gb": round(9.4 * s["token_usage"] + 0.6, 3),
            "graph_gb": 0.72,
            "token_capacity": float(token_capacity),
        },
        "queues": queues,
    }
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
        "version": "0.4.6",
        "accelerator": "cuda",
        "num_accelerators": 1,
        "process_start_time": START,
        "loads": [item],
    }
    return json.dumps(payload).encode()


def _metrics_text() -> bytes:
    """真实指标名 + 直方图三件套（``_sum``/``_count``/``_bucket{le}``）。"""
    s = _state()
    used_tokens = int(180_000 * s["token_usage"])
    lines = [
        "# HELP sglang:num_running_reqs Number of running requests",
        "# TYPE sglang:num_running_reqs gauge",
        f'sglang:num_running_reqs{{model_name="{MODEL}"}} {s["running"]:.1f}',
        f'sglang:num_queue_reqs{{model_name="{MODEL}"}} {s["queue"]:.1f}',
        # 开了优先级调度时 sglang 会另写一份 priority="<int>" 分档序列（见
        # metrics_collector._log_gauge_queue_count），我们的家族求和必须把它剔掉
        f'sglang:num_queue_reqs{{model_name="{MODEL}",priority="1"}} '
        f"{max(0.0, s['queue'] - 1):.1f}",
        f'sglang:num_streaming_sessions{{model_name="{MODEL}"}} {max(0.0, s["running"] - 1):.1f}',
        f"sglang:num_grammar_queue_reqs {s['grammar']:.1f}",
        f"sglang:num_paused_reqs {s['paused']:.1f}",
        f"sglang:token_usage {s['token_usage']:.4f}",
        f"sglang:full_token_usage {s['token_usage'] * 0.8:.4f}",
        f"sglang:cache_hit_rate {s['cache_hit_rate']:.4f}",
        f"sglang:num_used_tokens {used_tokens:.1f}",
        f"sglang:kv_available_tokens {180_000 - used_tokens:.1f}",
        f"sglang:num_pages {180_000 // 64:.1f}",
        f"sglang:gen_throughput {120 + 40 * math.sin(time.time() / 5.0):.2f}",
        f'sglang:prompt_tokens_total{{model_name="{MODEL}"}} {s["prompt_tokens"]:.1f}',
        f'sglang:generation_tokens_total{{model_name="{MODEL}"}} {s["generation_tokens"]:.1f}',
        f"sglang:num_requests_total {s['requests']:.1f}",
        f"sglang:num_retracted_requests_total {s['retracted']:.1f}",
        f"sglang:time_to_first_token_seconds_sum {s['ttft_sum']:.3f}",
        f"sglang:time_to_first_token_seconds_count {s['ttft_count']:.1f}",
        'sglang:time_to_first_token_seconds_bucket{le="0.1"} '
        f"{max(0.0, s['ttft_count'] * 0.25):.1f}",
        'sglang:time_to_first_token_seconds_bucket{le="0.5"} '
        f"{max(0.0, s['ttft_count'] * 0.8):.1f}",
        f'sglang:time_to_first_token_seconds_bucket{{le="1"}} {s["ttft_count"]:.1f}',
        f'sglang:time_to_first_token_seconds_bucket{{le="+Inf"}} {s["ttft_count"]:.1f}',
        f"sglang:e2e_request_latency_seconds_sum {s['e2e_sum']:.3f}",
        f"sglang:e2e_request_latency_seconds_count {s['e2e_count']:.1f}",
        f'sglang:e2e_request_latency_seconds_bucket{{le="0.5"}} {s["e2e_count"] * 0.3:.1f}',
        f'sglang:e2e_request_latency_seconds_bucket{{le="1"}} {s["e2e_count"] * 0.7:.1f}',
        f'sglang:e2e_request_latency_seconds_bucket{{le="2.5"}} {s["e2e_count"] * 0.95:.1f}',
        f'sglang:e2e_request_latency_seconds_bucket{{le="+Inf"}} {s["e2e_count"]:.1f}',
        f"sglang:queue_time_seconds_sum {s['queue_sum']:.3f}",
        f"sglang:queue_time_seconds_count {s['e2e_count']:.1f}",
        f'sglang:per_stage_req_latency_seconds_sum{{stage="prefill"}} {s["e2e_sum"] * 0.4:.3f}',
        f'sglang:per_stage_req_latency_seconds_count{{stage="prefill"}} {s["e2e_count"]:.1f}',
    ]
    return ("\n".join(lines) + "\n").encode()


def _stamp() -> str:
    """照搬 sglang 的时间戳形式：``[2026-12-10 03:15:22 TP0]``。"""
    return f"[{time.strftime('%Y-%m-%d %H:%M:%S')}{_TP_TAG}]"


def _log_writer() -> None:
    """往文件里追写引擎风格日志，让 ``--logs-path`` 能被端到端验。

    写的是**文件**而不是接口：sglang 没有 ``/logs``，日志只能从进程 stdout
    落到文件里再由我们尾读。行式得让 ``metrics/log_parser.py`` 认得：batch 行要能被
    ``_BATCH_RE`` 命中，里程碑要能命中 ``_MILESTONES``。
    """
    assert LOG_PATH is not None
    path = Path(LOG_PATH).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    startup = (
        "Init the model done.\n"
        "Capture cuda graph begin. This can take up to several minutes.\n"
        "Capture cuda graph end. Time elapsed: 3.21 s\n"
        "KV Cache is allocated. max_total_num_tokens: 180000\n"
        "The server is fired up and ready to roll!\n"
        "Application startup complete."
    )
    with path.open("a", encoding="utf-8") as fh:
        for line in startup.splitlines():
            fh.write(f"{_stamp()} {line}\n")
        fh.flush()
        tick = 0
        while True:
            time.sleep(0.7)
            s = _state()
            tick += 1
            if tick % 3 == 0:
                line = (
                    f"Decode batch. #running-req: {int(s['running'])}, "
                    f"#queue-req: {int(s['queue'])}, "
                    f"token usage: {s['token_usage']:.2f}, "
                    f"gen throughput (token/s): {120 + 40 * math.sin(time.time() / 5.0):.2f}, "
                    f"#new-token: {int(s['running']) * 8}"
                )
            else:
                line = (
                    f"Prefill batch. #new-seq: {max(1, int(s['waiting']))}, "
                    f"#new-token: {max(1, int(s['waiting'])) * 128}, "
                    f"#cached-token: {int(s['cache_hit_rate'] * 256)}, "
                    f"token usage: {s['token_usage']:.2f}, "
                    f"#running-req: {int(s['running'])}, "
                    f"#queue-req: {int(s['queue'])}"
                )
            # 隔一阵造一条异常行，让日志窗口的告警配色与里程碑分区真的被走到
            if tick % 23 == 0:
                line = f"Abort request for rid=abc{tick}"
            fh.write(f"{_stamp()} {line}\n")
            fh.flush()


class Handler(BaseHTTPRequestHandler):
    server_version = "sgl-fake/0.1"

    def do_GET(self) -> None:  # noqa: N802 - http.server 命名约定
        path = urlparse(self.path).path
        if path == "/health":
            self._reply(200, b"OK", "text/plain; charset=utf-8")
        elif path in ("/v1/loads", "/loads"):
            self._reply(200, _loads_payload(), "application/json")
        elif path == "/metrics":
            if not SERVE_METRICS:
                self._reply(404, b"metrics disabled", "text/plain; charset=utf-8")
            else:
                self._reply(200, _metrics_text(), "text/plain; version=0.0.4")
        elif path == "/get_model_info":
            self._reply(
                200,
                json.dumps(
                    {"model_path": MODEL, "tokenizer_path": MODEL, "is_multimodal": False}
                ).encode(),
                "application/json",
            )
        elif path in ("/server_info", "/get_server_info"):
            self._reply(
                200,
                json.dumps(
                    {
                        "internal_state": "DETACHED",
                        "prefill": [
                            {
                                "model_path": MODEL,
                                "tp_size": 1,
                                "dp_size": 1,
                                "max_total_num_tokens": 180_000,
                                "max_running_requests": 64,
                                "page_size": 64,
                                "enable_metrics": SERVE_METRICS,
                            }
                        ],
                    }
                ).encode(),
                "application/json",
            )
        else:
            self._reply(404, b'{"detail":"not found"}', "application/json")

    def do_POST(self) -> None:  # noqa: N802
        # 看板/CLI 的动作端点，一律假装成功
        self._reply(200, b'{"ok":true}', "application/json")

    def _reply(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[fake-sglang] {self.address_string()} {fmt % args}", flush=True)


def main() -> int:
    global SERVE_METRICS, MODEL, LOG_PATH
    parser = argparse.ArgumentParser(description="假 sglang 服务端（端到端验证用）")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--no-metrics", action="store_true", help="模拟没开 --enable-metrics")
    parser.add_argument(
        "--logs-path",
        default=None,
        metavar="FILE",
        help="把引擎风格日志追写到文件（配合 sgl dashboard --logs-path 验尾读）",
    )
    args = parser.parse_args()

    SERVE_METRICS = not args.no_metrics
    MODEL = args.model
    LOG_PATH = args.logs_path
    if LOG_PATH:
        # 真 sglang 的日志是重定向到文件的，我们这边也走文件，不走接口
        threading.Thread(target=_log_writer, name="fake-engine-log", daemon=True).start()
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(
        f"[fake-sglang] listening on http://{args.host}:{args.port} "
        f"(metrics={'on' if SERVE_METRICS else 'off'}, model={MODEL}, "
        f"logs={LOG_PATH or 'off'})",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
