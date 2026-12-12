"""轻量 i18n：点路径查表 + 语言回退。

与 vllm-cli 的行为一致（未命中返回 key 本身，便于肉眼发现漏译），但补两点：
- 支持 ``{name}`` 占位插值
- 语言解析顺序：显式设置 → ``SGL_CLI_LANG`` → ``LANG/LC_ALL`` → ``en``
"""

from __future__ import annotations

import json
import logging
import os
import re
import string
from importlib import resources
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SUPPORTED = ("zh", "en")
DEFAULT_LANGUAGE = "en"
_FALLBACK_CHAIN = {"zh": ("zh", "en"), "en": ("en",)}

#: 已经抱怨过的键：同一个 bug 在循环里刷屏会把真问题顶掉。
_WARNED: set[str] = set()


def _fields(template: str) -> set[str]:
    """模板里的具名占位符。

    用 ``string.Formatter`` 而不是正则：``{{literal}}`` 是转义的字面花括号，
    正则很容易把它当成占位符而误报「缺参」。
    """
    found: set[str] = set()
    for _, field, _, _ in string.Formatter().parse(template):
        if not field:
            continue
        head = re.split(r"[.\[]", field, maxsplit=1)[0]
        if head and not head.isdigit():
            found.add(head)
    return found


class I18nFormatError(ValueError):
    """``SGL_CLI_STRICT_I18N`` 下：文案占位符和调用点传的参对不上。"""


def _strict() -> bool:
    """调试开关：让「填不进去的模板」当场炸，而不是把花括号打上屏。

    默认不开：显示层为了一个漏传的参把整个命令弄崩不值得；但静默返回
    模板等于让 ``{error}`` 直接上屏，所以上面有 :mod:`scripts.audit_placeholders` 拦，
    这里只兵底。
    """
    return os.environ.get("SGL_CLI_STRICT_I18N", "").strip().lower() in {"1", "true", "yes"}


def detect_language() -> str:
    """按环境变量猜语言；非中文环境返回 ``en``。"""
    for var in ("SGL_CLI_LANG", "LC_ALL", "LC_MESSAGES", "LANG"):
        value = os.environ.get(var, "")
        if not value:
            continue
        lowered = value.lower()
        if lowered.startswith("zh") or "zh_cn" in lowered or "zh-cn" in lowered:
            return "zh"
        if lowered.startswith("en"):
            return "en"
    return DEFAULT_LANGUAGE


class I18nManager:
    """文案表加载器。"""

    def __init__(self, language: str | None = None) -> None:
        self._catalogs: dict[str, dict[str, str]] = {}
        self.language = self._resolve(language)

    def _resolve(self, language: str | None) -> str:
        if language and language != "auto" and language in SUPPORTED:
            return language
        return detect_language()

    def set_language(self, language: str) -> None:
        if language in ("auto", None):
            self.language = detect_language()
        elif language in SUPPORTED:
            self.language = language
        else:
            logger.warning("unsupported language %r, keeping %s", language, self.language)

    # ---- 查表 ----

    def _catalog(self, language: str) -> dict[str, str]:
        if language in self._catalogs:
            return self._catalogs[language]
        catalog: dict[str, str] = {}
        path = _locale_path(f"{language}.json")
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                catalog = _flatten(raw)
            except (OSError, json.JSONDecodeError) as exc:
                logger.error("locale %s unreadable: %s", language, exc)
        else:
            logger.warning("locale file missing: %s", path)
        self._catalogs[language] = catalog
        return catalog

    def get(self, key: str, /, **params: Any) -> str:
        """查 ``key``；全链未命中则返回 key 本身。

        ``key`` 是位置专用形参：文案里的占位符常叫 ``{key}``
        （``t("argform.env_value", key="SGLANG_OPT_X")``），若允许按关键字传
        查找键，这类模板永远填不进去，还会报 "multiple values for argument"。
        """
        for language in _FALLBACK_CHAIN.get(self.language, (self.language, "en")):
            catalog = self._catalog(language)
            if key in catalog:
                text = catalog[key]
                # 没传参不等于不用填：模板里有 ``{x}`` 而调用点一个参都没给，
                # 跟传错参是同一类 bug（``{x}`` 同样会原样上屏）。
                if params or _fields(text):
                    try:
                        return text.format(**params)
                    except (KeyError, IndexError, ValueError):
                        return self._format_failed(key, text, params)
                return text
        return key

    def _format_failed(self, key: str, template: str, params: dict[str, Any]) -> str:
        """模板填不进去：说一句话并原样返回；``SGL_CLI_STRICT_I18N`` 下直接抛。

        只说一次（``_WARNED``）：这种 bug 一旦存在就会在循环里反复触发，
        刷屏会把真正的问题顶掉。
        """
        wanted = _fields(template)
        missing = sorted(wanted - set(params))
        message = (
            f"i18n {key!r}: 模板要 {sorted(wanted)}，调用点给了 {sorted(params)}，缺 {missing}"
        )
        if _strict():
            raise I18nFormatError(message)
        if key not in _WARNED:
            _WARNED.add(key)
            logger.warning(message)
        return template

    def has(self, key: str, /) -> bool:
        return key in self._catalog(self.language)

    def available_languages(self) -> list[tuple[str, str]]:
        return [("zh", "简体中文"), ("en", "English")]


_manager: I18nManager | None = None


def get_i18n() -> I18nManager:
    global _manager
    if _manager is None:
        _manager = I18nManager()
    return _manager


def set_i18n(manager: I18nManager | None) -> None:
    """测试/启动时注入实例。"""
    global _manager
    _manager = manager


def t(key: str, /, **params: Any) -> str:
    """模块级快捷函数；未初始化时自动懒加载。

    ``key`` 位置专用，好让 ``{key}`` 这类占位符能当参数传进来
    （见 :meth:`I18nManager.get`）。
    """
    return get_i18n().get(key, **params)


def _flatten(data: dict[str, Any], prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in data.items():
        full = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out.update(_flatten(value, full))
        elif isinstance(value, str):
            out[full] = value
    return out


def _locale_path(filename: str) -> Path:
    try:
        return Path(str(resources.files("sgl_cli.i18n").joinpath("locales", filename)))
    except (FileNotFoundError, ModuleNotFoundError, OSError):  # pragma: no cover
        return Path(__file__).parent / "locales" / filename
