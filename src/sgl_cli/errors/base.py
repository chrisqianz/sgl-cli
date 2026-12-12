"""sgl-cli 错误层级。

设计要点：
- 每个错误自带 ``hint``（下一步该做什么）与 ``exit_code``（供脚本分流）。
- 交互模式下任何异常都不允许掉出主循环 —— 见 :func:`handles_errors`。
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Callable, TypeVar

from ..i18n import t

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


class SglCliError(Exception):
    """所有 sgl-cli 错误的基类。

    Attributes:
        message: 面向用户的一句话说明（已本地化）。
        hint: 可执行的下一步建议；``None`` 表示无建议。
        exit_code: 进程退出码。约定 1=一般失败 2=参数错误 3=服务未就绪 4=环境问题。
        recoverable: 交互模式下是否可继续（False 表示应退出主循环）。
        details: 附加上下文，供 ``--json`` 输出与日志使用。
    """

    exit_code: int = 1
    recoverable: bool = True

    def __init__(
        self,
        message: str,
        *,
        hint: str | None = None,
        exit_code: int | None = None,
        recoverable: bool | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        if exit_code is not None:
            self.exit_code = exit_code
        if recoverable is not None:
            self.recoverable = recoverable
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": type(self).__name__,
            "message": self.message,
            "hint": self.hint,
            "exit_code": self.exit_code,
            "recoverable": self.recoverable,
            "details": self.details,
        }

    def __str__(self) -> str:  # pragma: no cover - 表现层细节
        return self.message if not self.hint else f"{self.message}\nhint: {self.hint}"


class ConfigError(SglCliError):
    """配置文件 / profile / schema 损坏或不合法。"""

    exit_code = 2


class PortInUseError(SglCliError):
    """目标端口被占用。"""

    exit_code = 3

    def __init__(self, port: int, *, owner: str | None = None, **kw: Any) -> None:
        # 调用方可以自己带 hint/details（比如端口冲突时给出更好建议）；
        # 直接写死会让 super().__init__ 收到两个同名参数而 TypeError。
        hint = kw.pop("hint", None) or t("error.port_in_use_hint", port=port)
        details = {**{"port": port, "owner": owner}, **(kw.pop("details", None) or {})}
        super().__init__(
            t(
                "error.port_in_use",
                port=port,
                owner=t("error.port_in_use_owner", owner=owner) if owner else "",
            ),
            hint=hint,
            details=details,
            **kw,
        )


class ServerStartError(SglCliError):
    """sglang 子进程启动即失败。``stderr_tail`` 用于归因表匹配。"""

    exit_code = 4

    def __init__(
        self,
        message: str,
        *,
        stderr_tail: str = "",
        command: list[str] | None = None,
        **kw: Any,
    ) -> None:
        super().__init__(message, **kw)
        self.stderr_tail = stderr_tail
        self.command = command or []
        self.details.setdefault("stderr_tail", stderr_tail[-2000:])


class ServerNotReadyError(SglCliError):
    """启动了但健康检查超时。"""

    exit_code = 3


class ModelNotFoundError(SglCliError):
    """本地找不到模型目录 / HF 仓库不可达。"""

    exit_code = 4


class SglangNotFoundError(SglCliError):
    """环境里没有可用的 sglang。"""

    exit_code = 4

    def __init__(self, detail: str = "", **kw: Any) -> None:
        hint = kw.pop("hint", None) or t("error.sglang_not_found_hint")
        details = {**{"detail": detail}, **(kw.pop("details", None) or {})}
        super().__init__(
            t(
                "error.sglang_not_found",
                detail=t("error.sglang_not_found_detail", detail=detail) if detail else "",
            ),
            hint=hint,
            details=details,
            **kw,
        )


class UnknownArgumentError(SglCliError):
    """参数不在 ``sglang serve --help`` 同步出的参数表白名单里。

    启动前先拦下来，比让 sglang 在 30 秒后报 ``unrecognized arguments`` 便宜得多。
    """

    exit_code = 2

    def __init__(
        self, flags: list[str], *, suggestions: dict[str, str] | None = None, **kw: Any
    ) -> None:
        flags = list(flags)
        hints = "；".join(
            f"{flag} → {suggest}" for flag, suggest in (suggestions or {}).items() if suggest
        )
        hint = kw.pop("hint", None) or (
            t("error.unknown_argument_hint", hints=hints)
            if hints
            else t("error.unknown_argument_hint_sync")
        )
        details = {
            **{"flags": flags, "suggestions": suggestions or {}},
            **(kw.pop("details", None) or {}),
        }
        super().__init__(
            t("error.unknown_argument", flags=", ".join(flags)),
            hint=hint,
            details=details,
            **kw,
        )


class HttpError(SglCliError):
    """访问 sglang HTTP 端点失败。"""

    def __init__(self, url: str, status: int | None = None, detail: str = "", **kw: Any) -> None:
        hint = kw.pop("hint", None) or t("error.http_failed_hint")
        details = {
            **{"url": url, "status": status, "detail": detail[:500]},
            **(kw.pop("details", None) or {}),
        }
        super().__init__(
            t(
                "error.http_failed",
                url=url,
                status=t("error.http_failed_status", status=status) if status else "",
            ),
            hint=hint,
            details=details,
            **kw,
        )


class ParseError(SglCliError):
    """日志行 / --help 文本 / metrics 文本解析失败。

    解析失败**不应**冒泡打断看板：调用方通常只记 debug 并降级。
    """

    def __init__(self, message: str, *, raw: str = "", **kw: Any) -> None:
        super().__init__(message, details={"raw": raw[:500]}, **kw)


def handles_errors(func: F) -> F:
    """把异常转成人话并压住，保证交互主循环不掉出来。

    约定返回 ``bool``：True 成功 / False 失败。装饰后的函数返回 False 而非抛异常，
    调用方（菜单循环）据此决定继续还是退出。
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except SglCliError as exc:
            logger.warning("handled %s: %s", type(exc).__name__, exc.message)
            from ..ui.common import console  # 延迟导入，避免 ui -> errors 环

            console.print(f"[red]✗ {exc.message}[/red]")
            if exc.hint:
                console.print(f"[yellow]→ {exc.hint}[/yellow]")
            return False
        except KeyboardInterrupt:  # pragma: no cover - 用户主动中断
            console_print_dim(f"\n{t('error.interrupted')}")
            return False
        except Exception as exc:  # noqa: BLE001 - 兜底，绝不冒泡
            logger.exception("unhandled error in %s", getattr(func, "__name__", func))
            from ..ui.common import console

            console.print(f"[red]{t('error.internal', error=exc)}[/red]")
            console.print(f"[yellow]{t('error.stack_hint', path=_error_log_path())}[/yellow]")
            return False

    return wrapper  # type: ignore[return-value]


def _error_log_path() -> str:
    """堆栈到底落在哪个文件里。

    这句提示以前写死成 ``~/.local/state/sgl-cli/error.log`` —— 那个文件从来就没人写过，
    照着它去找日志的人只会多耗五分钟。真实位置由 :func:`_configure_logging` 决定
    （配置目录下的 ``sgl-cli.log``），所以这里**从配置算**，两边不会再对不上。
    """
    try:
        from ..config import get_config

        return str(get_config().config_dir / "sgl-cli.log")
    except Exception:  # noqa: BLE001 - 提示行不能因为配置读不了再炸一次
        return (
            "~/.config/sgl-cli/sgl-cli.log"  # 真默认值，见 config/manager.py::_resolve_config_dir
        )


def console_print_dim(text: str) -> None:  # pragma: no cover - 极小 helper
    try:
        from ..ui.common import console

        console.print(f"[dim]{text}[/dim]")
    except Exception:  # noqa: BLE001
        pass
