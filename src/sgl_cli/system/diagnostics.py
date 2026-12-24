"""环境探测：把"这台机器能不能起 sglang"变成一个可展示的结构。

四件事分开探测，因为它们失败的原因完全不同：
- **sglang** 缺失 → 用户要装包；
- **GPU** 缺失 → 可能只是没驱动 / 没 nvidia-smi，但也可能压根是台 CPU 机器；
- **配置目录** 不可写 → 起服务时才炸，不如提前一步说清楚；
- **参数表** 过期 → 不拦启动，但参数表单会少新选项，值得一句「去同步」的提醒。

探测有 5 秒缓存：欢迎面板、``system info``、看板状态栏都要用，
每次都 fork 一次 ``nvidia-smi`` 会让界面发黏。
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import get_config
from ..i18n import t

#: 探测结果缓存时长（秒）。够覆盖"启动 → 看板 → 退出"一轮，又不至于过期太久。
CACHE_TTL = 5.0


@dataclass
class Check:
    """一条体检结果。``ok=False`` 时 ``fix`` 必须给出可执行动作。"""

    name: str
    ok: bool
    detail: str = ""
    fix: str = ""
    severity: str = "error"  # error | warn

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "detail": self.detail,
            "fix": self.fix,
            "severity": self.severity,
        }


@dataclass
class ProbeReport:
    """一次完整探测的结果。"""

    probed_at: float = field(default_factory=time.time)
    sglang: dict[str, Any] = field(default_factory=dict)
    python: dict[str, Any] = field(default_factory=dict)
    gpu: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)

    @property
    def healthy(self) -> bool:
        return all(c.ok for c in self.checks if c.severity == "error")

    def to_detection(self) -> dict[str, Any]:
        """转成欢迎面板 / 看板状态栏吃的精简形状。"""
        return {
            "sglang": dict(self.sglang),
            "python": dict(self.python),
            "gpu": {
                "devices": self.gpu.get("devices", []),
                "tool": self.gpu.get("backend", ""),
                "available": self.gpu.get("available", False),
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "probed_at": self.probed_at,
            "sglang": self.sglang,
            "python": self.python,
            "gpu": self.gpu,
            "config": self.config,
            "healthy": self.healthy,
            "checks": [c.to_dict() for c in self.checks],
        }


class EnvironmentProber:
    """环境探测器（线程内复用，跨线程请各自新建）。"""

    def __init__(self, *, binary: str | None = None) -> None:
        self._binary = binary
        self._cached: ProbeReport | None = None
        self._cached_at = 0.0

    # ---- 对外 ----

    def probe(self, *, force: bool = False) -> ProbeReport:
        now = time.time()
        if self._cached is not None and not force and now - self._cached_at < CACHE_TTL:
            return self._cached
        report = self._probe()
        self._cached = report
        self._cached_at = now
        return report

    # ---- 各子系统 ----

    def _probe(self) -> ProbeReport:
        config = get_config()
        binary = self._binary or config.get_sglang_binary() or "sglang"
        # 说清这个 binary 哪来的：用户问的就是“它自己找到的还是我配置的”
        probe = getattr(config, "sglang_binary_is_auto", None)
        if self._binary:
            source = "override"
        elif callable(probe) and probe():
            source = "auto"
        else:
            source = "config"
        report = ProbeReport()

        report.sglang = self._probe_sglang(binary, source=source)
        report.python = self._probe_python()
        report.gpu = self._probe_gpu()
        report.config = self._probe_config(config)

        report.checks.append(self._sglang_check(report.sglang))
        report.checks.append(self._gpu_check(report.gpu))
        report.checks.append(self._schema_check())
        report.checks.append(self._python_check(report.python, report.sglang))
        report.checks.append(self._config_check(report.config))
        return report

    def _probe_sglang(self, binary: str, *, source: str = "config") -> dict[str, Any]:
        path = shutil.which(binary)
        info: dict[str, Any] = {
            "binary": binary,
            "path": path,
            "version": None,
            "importable": False,
            "source": source,
        }
        if path is None:
            # 装了包但没暴露可执行文件（比如只在某个 venv 里）也认出来，
            # 否则用户明明能 import 却被提示"未安装"，非常误导。
            version = self._version_from_metadata()
            if version:
                info["importable"] = True
                info["version"] = version
                info["path"] = f"(python -m sglang, {version})"
            return info

        info["version"] = self._version_from_command(path) or self._version_from_metadata()
        return info

    @staticmethod
    def _version_from_command(path: str) -> str | None:
        try:
            out = subprocess.run(  # noqa: S603 - path 来自 which()，不是用户拼接
                [path, "--version"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        text = (out.stdout or out.stderr or "").strip()
        for line in text.splitlines():
            for token in reversed(line.split()):
                if token[:1].isdigit() and "." in token:
                    return token
        # sglang 1.0.0 的 ``--version`` 只吐 usage（``usage: sglang [-h] {serve,…}``），
        # 当成版本号显示到 doctor 里很误导 —— 交给调用方回退到包元数据。
        return None

    @staticmethod
    def _version_from_metadata() -> str | None:
        try:
            from importlib.metadata import version

            return version("sglang")
        except Exception:  # noqa: BLE001 - 包不存在/元数据损坏都当"没装"
            return None

    @staticmethod
    def _probe_python() -> dict[str, Any]:
        info: dict[str, Any] = {
            "executable": sys.executable,
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": f"{platform.system()}-{platform.machine()}",
        }
        # 探的是「这台机器上 sglang 能不能真跑起来」那几个依赖：
        # torch=运行时，transformers=分词器/配置，triton=算子，
        # xgrammar=结构化输出，flashinfer=attention 后端。
        # 这里历史上探的是 vllm —— 那是从 vllm-cli 搬过来的残留，对本项目零信息量。
        for module in ("torch", "transformers", "triton", "xgrammar", "flashinfer"):
            info[f"has_{module}"] = _module_available(module)
        if info.get("has_torch"):
            info["cuda_available"] = _torch_cuda_available()
            # 只读包元数据，不 import torch：doctor 要快，import torch 数秒。
            try:
                from importlib.metadata import version as _pkg_version

                info["torch_version"] = _pkg_version("torch")
            except Exception:  # noqa: BLE001 - 元数据缺失就当不知道版本
                pass
        return info

    @staticmethod
    def _probe_gpu() -> dict[str, Any]:
        from ..metrics.sources import GpuSource

        try:
            snapshot = GpuSource().fetch()
        except Exception as exc:  # noqa: BLE001 - 探测失败不该让 CLI 崩
            return {"available": False, "backend": "none", "devices": [], "error": str(exc)}
        return {
            "available": bool(snapshot.available),
            "backend": snapshot.backend,
            "devices": snapshot.devices,
            "memory_used": snapshot.memory_used,
            "memory_total": snapshot.memory_total,
            "average_utilization": snapshot.average_utilization,
            "error": snapshot.error,
        }

    @staticmethod
    def _probe_config(config: Any) -> dict[str, Any]:
        directory = config.config_file.parent
        try:
            writable = os.access(directory, os.W_OK) if directory.exists() else False
        except OSError:  # pragma: no cover - 权限奇怪的挂载点
            writable = False
        return {
            "dir": str(directory),
            "exists": directory.exists(),
            "writable": writable,
            "file": str(config.config_file),
            "has_config": config.config_file.exists(),
            "logs_dir": str(config.logs_dir),
        }

    # ---- 体检条目 ----

    @staticmethod
    def _sglang_check(sglang: dict[str, Any]) -> Check:
        if sglang.get("path"):
            detail = f"{sglang.get('version') or '?'} · {sglang['path']}"
            if sglang.get("source") == "auto":
                detail += f" · {t('doctor.sglang_auto')}"
            elif sglang.get("source") == "config":
                detail += f" · {t('doctor.sglang_manual')}"
            return Check("sglang", True, detail)
        return Check(
            "sglang",
            False,
            f"{sglang.get('binary')} not found on PATH",
            t("doctor.sglang_hint"),
        )

    @staticmethod
    def _schema_check() -> Check:
        """参数表新不新 —— 这是唯一一张「会逐期」的表。

        老表只记 ``warn``：参数表旧不致于把服务卡住（启动那一路只提醒不拒），
        但它是真会让参数表单少选项、下拉少候选的东西，值得一行提醒去重拉。
        随包精简表（本机没装 sglang）由 :meth:`SchemaManager.is_stale` 挡掉，
        不在这里催“去同步”这种做不到的动作。
        """
        from ..config.schemas import get_schema_manager

        schema = get_schema_manager()
        count = len(schema.list_all_arguments())
        source = str(schema.source or "bundled")
        age = schema.age_days()
        if not schema.is_stale():
            detail = f"{count} args · {source}" + (f" · {age}d ago" if age is not None else "")
            return Check(t("doctor.schema_label"), True, detail)
        return Check(
            t("doctor.schema_label"),
            False,
            t("doctor.schema_stale", days=age, count=count, source=source),
            t("doctor.schema_stale_hint"),
            severity="warn",
        )

    @staticmethod
    def _gpu_check(gpu: dict[str, Any]) -> Check:
        devices = gpu.get("devices") or []
        if devices:
            total = gpu.get("memory_total")
            return Check(
                "gpu",
                True,
                f"{len(devices)} × {devices[0].get('name', 'GPU')} via {gpu.get('backend')} · {int(total)}MiB"
                if total
                else f"{len(devices)} GPU via {gpu.get('backend')}",
            )
        if gpu.get("error"):
            return Check(
                "gpu",
                False,
                str(gpu["error"]),
                t("doctor.gpu_driver_hint"),
                severity="warn",
            )
        return Check(
            "gpu",
            False,
            "no GPU visible",
            t("doctor.cpu_only_hint"),
            severity="warn",
        )

    @staticmethod
    def _python_check(python: dict[str, Any], sglang: dict[str, Any] | None = None) -> Check:
        minor = python.get("version", "0.0").split(".")
        try:
            supported = int(minor[0]) >= 3 and int(minor[1]) >= 9
        except (ValueError, IndexError):
            supported = True
        if not supported:
            return Check(
                "python",
                False,
                t("doctor.python_old", version=python.get("version")),
                t("doctor.python_old_hint"),
            )
        detail = f"{python.get('version')} · {python.get('executable')}"
        if python.get("has_torch") is False:
            return Check(
                "python",
                True,
                detail + t("doctor.torch_missing"),
                t("doctor.torch_missing_hint"),
                severity="warn",
            )
        # sglang 1.0.1 强制 PyTorch 2.15 + CUDA 13.4：torch 老版本只报 warn，
        # 不判失败 —— 本机没装 sglang 或装的是旧版时这条不该出现。
        sglang_version = _version_tuple((sglang or {}).get("version"))
        torch_version = _version_tuple(python.get("torch_version"))
        if (
            sglang_version is not None
            and sglang_version >= (1, 0, 1)
            and torch_version is not None
            and torch_version < (2, 15)
        ):
            return Check(
                "python",
                True,
                detail + t("doctor.torch_too_old", version=python["torch_version"]),
                t("doctor.torch_too_old_hint"),
                severity="warn",
            )
        return Check("python", True, detail)

    @staticmethod
    def _config_check(config: dict[str, Any]) -> Check:
        if not config.get("exists"):
            return Check("config dir", True, t("doctor.config_first_run", dir=config.get("dir")))
        if not config.get("writable"):
            return Check(
                "config dir",
                False,
                t("doctor.config_unwritable", dir=config.get("dir")),
                t("doctor.config_unwritable_hint"),
            )
        return Check("config dir", True, str(config.get("dir")))


# ---- 模块级辅助 ----


def _version_tuple(raw: Any) -> tuple[int, ...] | None:
    """``'2.15.0+cu134'`` → ``(2, 15, 0)``；读不出的版本给 ``None``（不猜）。"""
    if not raw:
        return None
    parts: list[int] = []
    for piece in str(raw).split("."):
        # 只取前导数字："0+cu134" 是 0，不是 134
        digits = ""
        for ch in piece:
            if not ch.isdigit():
                break
            digits += ch
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) if parts else None


def _module_available(name: str) -> bool:
    try:
        from importlib.util import find_spec

        return find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _torch_cuda_available() -> bool:
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - torch 装坏/无 CUDA 都算 False
        return False


_prober: EnvironmentProber | None = None


def get_prober(*, binary: str | None = None) -> EnvironmentProber:
    """进程级单例：欢迎面板与看板共用一份缓存。"""
    global _prober  # noqa: PLW0603
    if _prober is None or (binary and _prober._binary != binary):  # noqa: SLF001
        _prober = EnvironmentProber(binary=binary)
    return _prober


def detect_environment(*, force: bool = False) -> dict[str, Any]:
    """给欢迎面板 / 看板状态栏用的快捷入口。"""
    return get_prober().probe(force=force).to_detection()


def local_model_dirs(*, extra: list[Path] | None = None) -> list[Path]:
    """候选模型目录：默认 HF 缓存 + 用户配的目录，去重后按存在性过滤。"""
    config = get_config()
    candidates: list[Path] = [
        Path(p).expanduser() for p in config.get("model.local_dirs", []) or []
    ]
    candidates += [
        Path.home() / ".cache" / "huggingface" / "hub",
        Path("/models"),
        Path("/data/models"),
    ]
    candidates += [Path(p).expanduser() for p in (extra or [])]
    seen: set[str] = set()
    out: list[Path] = []
    for path in candidates:
        key = str(path)
        if key in seen or not path.exists():
            seen.add(key)
            continue
        seen.add(key)
        out.append(path)
    return out
