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
#: ``/ready`` 只做 ``is_pause`` / ``is_healthy`` 判断，不跑生成 —— 就绪轮询用它，2 秒足够。
READY_TIMEOUT = 2.0
#: ``/health`` 在 sglang 里是**真跑一次 1 token 生成**（``SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION``
#: 默认 True），服务端按秒轮询、上限 ``SGLANG_HEALTH_CHECK_TIMEOUT``（默认 20 秒）。
#: 也就是**最快也要 1 秒**才可能回 200。以前这里只给 1.5 秒：卡被别的进程（例如另一个
#: 推理服务）挤住时，首次生成远超 0.5 秒 → 每次探测都超时 → 就绪判定永远不通过，
#: 真机表现就是「日志都打到 startup_complete 了，菜单还干等 3 分钟一句话不说」。
HEALTH_TIMEOUT = 12.0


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
            response = httpx.get(
                url, params=params, timeout=timeout or self.timeout, trust_env=False
            )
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

    def _status(self, path: str, *, timeout: float) -> int | None:
        """GET 一次只取状态码；网络层失败回 ``None``（轮询用，绝不抛）。"""
        url = f"{self.base_url}{path}"
        try:
            return httpx.get(url, timeout=timeout, trust_env=False).status_code
        except httpx.HTTPError as exc:
            logger.debug("client: %s 探测失败：%s", path, exc)
            return None

    def ready(self, *, timeout: float = READY_TIMEOUT) -> bool | None:
        """``/ready`` —— 不跑生成的就绪位。

        返回 ``True`` / ``False``；``None`` 表示这个版本没有该端点（404）或压根连不上，
        调用方应退回 ``/health``。就绪轮询必须先用它：``/health`` 会真跑一次生成，
        拿它当「起没起来」的唯一判据会把慢首次生成误判成没起来。
        """
        code = self._status("/ready", timeout=timeout)
        if code is None or code == 404:
            return None
        return code == 200

    def health(self, *, timeout: float = HEALTH_TIMEOUT) -> bool:
        """``/health`` 探活。返回 False 而非抛异常，供轮询使用。

        超时必须给足：这个端点服务端自己要跑一次 1 token 生成再按秒轮询。
        """
        try:
            return self._get("/health", timeout=timeout).status_code == 200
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
            return httpx.post(url, timeout=self.timeout, trust_env=False, **kw)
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
            if self.wait_health(timeout=max(0.5, min(3.0, deadline - time.monotonic()))):
                return True
            time.sleep(interval)
        return False

    def wait_health(self, *, timeout: float = HEALTH_TIMEOUT) -> bool:
        """一次「能真正服务」的判定：先看 ``/ready``，再用 ``/health`` 确认。

        顺序很重要：``/ready`` 便宜（不跑生成），先把它当闸门；只有服务自认为
        可以接活之后才去跑 ``/health`` 的那次真生成，避免在还没就绪时反复
        往服务里塞被遗弃的 health 生成任务。
        """
        if self.ready() is False:
            return False
        return self.health(timeout=timeout)
