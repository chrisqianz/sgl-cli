"""一次性补齐监控（告警窗口 + GPU 温度/功耗）用到的文案键（zh + en）。

与 :mod:`scripts.add_cli_keys` 同形：只补缺失键，已有键**不覆盖**（人工改过的
译文不能被脚本冲掉）。跑完请再跑 ``scripts/audit_locales.py`` 确认 0 缺失。
"""

import json
from pathlib import Path

LOCALES = Path("src/sgl_cli/i18n/locales")

K: dict[str, tuple[str, str]] = {
    # ---------------------------------------------------------------- 告警窗口
    "pane.alerts": ("告警", "Alerts"),
    "alert.server_stopped": (
        "服务端已停止：看板显示的是最后一次采到的数据",
        "server stopped: the dashboard shows the last collected frame",
    ),
    "alert.loads_error": (
        "/v1/loads 采集失败：{error}",
        "/v1/loads collection failed: {error}",
    ),
    "alert.loads_degraded": (
        "/v1/loads 只拿到部分字段（服务端版本偏旧？）",
        "/v1/loads returned only partial fields (older sglang?)",
    ),
    "alert.metrics_off": (
        "未开 --enable-metrics：吞吐、延迟、命中率不可见",
        "--enable-metrics is off: throughput, latency and hit rate are hidden",
    ),
    "alert.queue_backlog": (
        "排队积压：{queue} 个请求在等",
        "queue backlog: {queue} requests waiting",
    ),
    "alert.kv_full": (
        "KV Cache 占用 {pct}，即将触发 retract",
        "KV cache at {pct}: retract is about to trigger",
    ),
    "alert.kv_high": ("KV Cache 占用 {pct}", "KV cache at {pct}"),
    "alert.retracted": (
        "自启动以来累计抢占 {count} 个请求",
        "{count} requests retracted since start",
    ),
    "alert.cache_hit_low": (
        "前缀命中率仅 {pct}，缓存基本没命中",
        "prefix cache hit rate only {pct}: cache is barely reused",
    ),
    "alert.gpu_hot": ("GPU {index} 温度 {temp}°C", "GPU {index} at {temp}°C"),
    "alert.gpu_saturated": ("GPU 利用率 {pct}，已满载", "GPU utilization {pct}: saturated"),
    "alert.gpu_missing": (
        "读不到 GPU 遥测（无 pynvml / nvidia-smi）",
        "no GPU telemetry (no pynvml / nvidia-smi)",
    ),
    "alert.none": ("无告警：运行 {running}", "no alerts: {running} running"),
    "alert.more": ("另有 {count} 条未显示", "{count} more not shown"),
    # ---------------------------------------------------------------- GPU 四合一
    "field.temperature": ("温度", "temp"),
    "field.temperature_peak": ("峰值", "peak"),
    "field.power": ("功耗", "power"),
    "field.power_total": ("合计", "total"),
    "common.no_data": ("无数据", "no data"),
}


def _split(key: str) -> list[str]:
    return key.split(".")


def _merge(catalog: dict, key: str, value: str) -> bool:
    """写入 ``key``；已存在则不动，返回是否发生写入。"""
    parts = _split(key)
    node = catalog
    for part in parts[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            node[part] = nxt
        node = nxt
    if parts[-1] in node:
        return False
    node[parts[-1]] = value
    return True


def main() -> int:
    for name, index in (("zh.json", 0), ("en.json", 1)):
        path = LOCALES / name
        catalog = json.loads(path.read_text(encoding="utf-8"))
        added = sum(1 for key, pair in K.items() if _merge(catalog, key, pair[index]))
        path.write_text(
            json.dumps(catalog, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"{name}: +{added} keys, total {len(K)} candidates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
