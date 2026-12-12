"""错误层：调用方覆盖 ``hint`` / ``details`` 不能把构造函数炸掉。

``ServerManager.build_plan`` 会这样调用::

    raise SglangNotFoundError("no sglang binary configured", hint="run `sgl system doctor`…")

而 ``SglangNotFoundError.__init__`` 原先把 ``hint=t(...)`` 写死后又 ``**kw`` 透传，
于是 ``SglCliError.__init__() got multiple values for keyword argument 'hint'`` ——
用户正好在最需要建议的时候看到 TypeError。``details`` 同理。
"""

from __future__ import annotations

import pytest

from sgl_cli.errors.base import (
    HttpError,
    PortInUseError,
    SglangNotFoundError,
    SglCliError,
    UnknownArgumentError,
)

# (类, 构造参数) —— 每个自定义 __init__ 的子类都要覆盖到
CASES = [
    (SglangNotFoundError, ("0.5.9 too old",)),
    (PortInUseError, (30000,)),
    (UnknownArgumentError, (["--tp"],)),
    (HttpError, ("http://127.0.0.1:30000/health", 503, "boom")),
]


@pytest.mark.parametrize("cls,args", CASES, ids=lambda v: getattr(v, "__name__", str(v))[:40])
def test_explicit_hint_wins_over_default(cls, args):
    exc = cls(*args, hint="do this instead")
    assert exc.hint == "do this instead"


@pytest.mark.parametrize("cls,args", CASES, ids=lambda v: getattr(v, "__name__", str(v))[:40])
def test_default_hint_survives_when_not_overridden(cls, args):
    exc = cls(*args)
    # 不传 hint 也要拿到本地化默认建议（不是 None、不是空串）
    assert isinstance(exc.hint, str)
    assert exc.hint.strip()


@pytest.mark.parametrize("cls,args", CASES, ids=lambda v: getattr(v, "__name__", str(v))[:40])
def test_caller_details_merge_with_defaults(cls, args):
    exc = cls(*args, details={"extra": 1})
    assert exc.details["extra"] == 1
    # 子类自带的上下文不能被覆盖掉
    assert set(exc.details) - {"extra"}


@pytest.mark.parametrize("cls,args", CASES, ids=lambda v: getattr(v, "__name__", str(v))[:40])
def test_exit_code_and_message_intact(cls, args):
    exc = cls(*args, hint="x")
    assert isinstance(exc, SglCliError)
    assert exc.exit_code == cls.exit_code
    # __str__ 设成“正文 + hint”，所以只能包含而不能相等
    assert exc.message in str(exc)
    assert "hint: x" in str(exc)


def test_constructor_signature_collisions_are_gone():
    """回归：这些调用曾经是 TypeError（重复关键字参数）。"""
    assert (
        SglangNotFoundError("nope", hint="run `sgl system doctor`").hint
        == "run `sgl system doctor`"
    )
    exc = UnknownArgumentError(["--tp"], suggestions={"--tp": "--tp-size"}, hint="try again")
    assert exc.hint == "try again"
    assert exc.details["suggestions"] == {"--tp": "--tp-size"}
    assert (
        HttpError("http://x/health", 500, "detail", hint="check the port", exit_code=7).exit_code
        == 7
    )


def test_unknown_keyword_still_rejected():
    with pytest.raises(TypeError):
        SglangNotFoundError("nope", nonsense=1)
