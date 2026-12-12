"""SGLang HTTP 客户端（httpx）。

只覆盖 sgl-cli 用到的端点。**不缓存连接**在渲染线程里：所有调用都发生在采集线程
或显式的用户动作里（DESIGN §3.2 —— 渲染线程零 IO）。
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 3.0


class ServerUnavailable(Exception):
    """服务不可达（连接失败 / 超时 / 5xx）。"""

    def __init__(self, url: str, reason: str) -> None:
        super().__init__(f"{url}: {reason}")
        self.url = url
        self.reason = reason


class ServerClient:
    """同步客户端。

    Args:
        base_url: 形如 ``http://127.0.0.1:30000``（无尾部斜杠）。
        timeout: 单次请求超时秒数。采集线程用短超时，避免拖慢刷新节奏。
    """

    def __init__(self, base_url: str, *, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    # ---- 内部 ----

    def _get(
        self, path: str, *, params: dict[str, Any] | None = None, timeout: float | None = None
    ) -> httpx.Response:
        url = f"{self.base_url}{path}"
        try:
            response = httpx.get(url, params=params, timeout=timeout or self.timeout)
        except httpx.HTTPError as exc:
            raise ServerUnavailable(url, type(exc).__name__) from exc
        if response.status_code >= 500:
            raise ServerUnavailable(url, f"HTTP {response.status_code}")
        return response

    def _get_json(self, path: str, **kw) -> Any:
        response = self._get(path, **kw)
        if response.status_code >= 400:
            raise ServerUnavailable(f"{self.base_url}{path}", f"HTTP {response.status_code}")
        try:
            return response.json()
        except ValueError as exc:
            raise ServerUnavailable(f"{self.base_url}{path}", "invalid JSON") from exc

    # ---- 探活与信息 ----

    def health(self) -> bool:
        """``/health`` 探活。返回 False 而非抛异常，供轮询使用。"""
        try:
            return self._get("/health", timeout=min(1.5, self.timeout)).status_code == 200
        except ServerUnavailable:
            return False

    def model_info(self) -> dict[str, Any]:
        try:
            data = self._get_json("/get_model_info")
        except ServerUnavailable:
            return {}
        return data if isinstance(data, dict) else {}

    def server_info(self) -> dict[str, Any]:
        """``/server_info``。含 ``internal_states``（每 DP rank 的内部状态）。

        注意：``/get_server_info`` 已 deprecated 且会在服务端打 warning，
        统一走 ``/server_info``。
        """
        try:
            data = self._get_json("/server_info")
        except ServerUnavailable:
            return {}
        return data if isinstance(data, dict) else {}

    def is_metrics_enabled(self) -> bool | None:
        """``/metrics`` 是否可用。``None`` 表示未探测（服务不可达）。"""
        try:
            response = self._get("/metrics", timeout=min(2.0, self.timeout))
        except ServerUnavailable:
            return None
        return response.status_code == 200

    # ---- 指标 ----

    def loads(self, *, include: str = "all", dp_rank: int | None = None) -> dict[str, Any]:
        """``GET /v1/loads`` —— 无需开 ``--enable-metrics`` 的最佳单一来源。

        Returns:
            ``{timestamp, version, loads: [...], ...}``；不可用时 ``{}``。
        """
        params: dict[str, Any] = {"include": include, "format": "json"}
        if dp_rank is not None:
            params["dp_rank"] = dp_rank
        try:
            data = self._get_json("/v1/loads", params=params, timeout=min(2.5, self.timeout))
        except ServerUnavailable:
            return {}
        return data if isinstance(data, dict) else {}

    def metrics_text(self) -> str:
        """``GET /metrics`` 的 Prometheus 文本；失败返回空串。"""
        try:
            response = self._get("/metrics", timeout=min(2.5, self.timeout))
        except ServerUnavailable:
            return ""
        if response.status_code != 200:
            return ""
        return response.text

    # ---- 动作 ----

    def flush_cache(self) -> bool:
        """清空 Radix 前缀缓存。"""
        try:
            return self._post("/flush_cache").status_code == 200
        except ServerUnavailable:
            return False

    def start_profile(self, **params: Any) -> bool:
        try:
            return self._post("/start_profile", json=params).status_code == 200
        except ServerUnavailable:
            return False

    def stop_profile(self) -> bool:
        try:
            return self._post("/stop_profile").status_code == 200
        except ServerUnavailable:
            return False

    def _post(self, path: str, **kw) -> httpx.Response:
        url = f"{self.base_url}{path}"
        try:
            return httpx.post(url, timeout=self.timeout, **kw)
        except httpx.HTTPError as exc:
            raise ServerUnavailable(url, type(exc).__name__) from exc

    # ---- 就绪等待 ----

    def wait_ready(self, *, timeout: float = 120.0, interval: float = 1.0, is_alive=None) -> bool:
        """轮询直到 ``/health`` 200。

        Args:
            is_alive: 可选回调；返回 False 表示子进程已退出，立即停止等待。

        Returns:
            就绪返回 True；超时或进程退出返回 False。
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if is_alive is not None and not is_alive():
                return False
            if self.health():
                return True
            time.sleep(interval)
        return False
