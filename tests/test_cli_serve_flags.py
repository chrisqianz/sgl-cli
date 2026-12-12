"""``sgl serve`` 的两个易用性契约：档位名说清楚、``--`` 后面的自家开关要说清楚。

两条都是远端实测里真踩到的：报「缺少模型路径」把人往错方向引；
``-- --tp 4 --dry-run`` 里 ``--dry-run`` 被当成 sglang 的未知参数，整条命令挂掉。
"""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from sgl_cli.cli import main
from sgl_cli.server.manager import ServerManager


def run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch) -> list[str]:
    """临时配置目录 + 英文文案 + 一个假 sglang，返回全局参数前缀。"""
    args = ["--config-dir", str(tmp_path / "cfg"), "--lang", "en"]
    binary = tmp_path / "venv" / "bin" / "sglang"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)  # discovery 用 os.access(X_OK) 判定可用性
    assert run(*args, "config", "set", "sglang.binary", str(binary))[0] == 0
    # 别被开发机上真的 sglang 救了：找不到就该按「找不到」演
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(ServerManager, "port_in_use", lambda self, port, host=None: False)
    return args


# ---- 档位名不存在 ----


def test_unknown_profile_name_says_so(cfg, tmp_path):
    code, out, err = run(*cfg, "serve", "--profile", "no-such-profile", "--dry-run")
    text = out + err
    assert code == 2
    assert "Profile not found: no-such-profile" in text
    assert "profile list" in text  # 指个能自查的方向
    assert "Missing model path" not in text  # 别再报成缺模型


def test_known_profile_still_starts(cfg, tmp_path):
    assert run(*cfg, "profile", "create", "keep", "--model", "/models/keep")[0] == 0
    code, out, err = run(*cfg, "serve", "--profile", "keep", "--dry-run", "--json")
    assert code == 0, err
    assert json.loads(out)["model_path"] == "/models/keep"


# ---- 自家开关被 `--` 吞掉 ----


def test_cli_flags_after_dashdash_are_flagged(cfg):
    """``-- --tp 4`` 是透传，但 ``--json`` 这种全局开关被吞在这儿最坑，要提醒。"""
    code, out, err = run(*cfg, "serve", "/models/x", "--dry-run", "--", "--tp", "4", "--json")
    text = out + err
    assert code == 0, text
    assert "go to sglang" in text and "--json" in text


def test_cli_serve_warns_but_keeps_flag_absent_from_every_layer(cfg):
    """两层表（内置 45 + 同步表）都没有的开关：提醒，但不吞。

    和上面那条是一对：``--json`` 不在 sglang 参数表里、但在 sgl 自己的全局
    开关表里，所以只说「这该问 sglang」；``--nope-flag`` 两层表全查无，于是
    提示去 ``sgl schema sync``。两种都不拦启动、都原样透传 —— 表可能只是旧，
    把用户明确写下的开关吞掉才是真事故。
    """
    code, out, err = run(*cfg, "serve", "/models/x", "--dry-run", "--json", "--", "--nope-flag")
    assert code == 0, out + err
    text = " ".join((out + err).split())
    assert "not in the local sglang argument table" in text
    assert "--nope-flag" in text and "schema sync" in text
    assert json.loads(out)["arguments"]["--nope-flag"] is True


def test_real_sglang_flags_after_dashdash_stay_quiet(cfg):
    """``-- --tp 4`` 是合法透传，别拿提醒烦人。"""
    code, out, err = run(*cfg, "serve", "/models/x", "--dry-run", "--json", "--", "--tp", "4")
    assert code == 0, err
    payload = json.loads(out)
    assert "go to sglang" not in out + err
    assert payload["arguments"]["--tp"] == 4


# ---- --set model_path= 是给模型的，不是给 sglang 的 ----


def test_set_model_path_actually_sets_the_model(cfg):
    """回归：这条以前被清理循环 pop 掉，然后报「缺少模型路径」。"""
    code, out, err = run(
        *cfg, "serve", "--set", "model_path=/models/from-set", "--dry-run", "--json"
    )
    assert code == 0, out + err
    assert json.loads(out)["model_path"] == "/models/from-set"


def test_set_dashed_model_path_also_works(cfg):
    code, out, err = run(*cfg, "serve", "--set", "model-path=/models/dashed", "--dry-run", "--json")
    assert code == 0, out + err
    assert json.loads(out)["model_path"] == "/models/dashed"


def test_positional_model_beats_set_model_path(cfg):
    code, out, err = run(
        *cfg,
        "serve",
        "/models/positional",
        "--set",
        "model-path=/models/from-set",
        "--dry-run",
        "--json",
    )
    assert code == 0, out + err
    assert json.loads(out)["model_path"] == "/models/positional"


def test_set_model_path_does_not_leak_into_arguments(cfg):
    """模型键不该再作为 sglang 参数下发一遍（argv 里 --model-path 只出现一次）。"""
    code, out, err = run(*cfg, "serve", "--set", "model-path=/models/only", "--dry-run", "--json")
    assert code == 0, out + err
    assert "--model-path" not in json.loads(out)["arguments"]


# ---- 拼写门禁别误杀 sglang 自己的参数 ----


def test_real_sglang_flag_looking_like_ours_is_not_a_typo(cfg):
    """``--log-level`` 和 sgl 的 ``--log-file`` 只差一点，但它是 sglang 的真参数。"""
    code, out, err = run(
        *cfg, "serve", "/models/x", "--dry-run", "--json", "--", "--log-level", "debug"
    )
    assert code == 0, out + err
    assert "did you mean" not in (out + err).lower()
    assert json.loads(out)["arguments"]["--log-level"] == "debug"


def test_typo_of_our_own_flag_is_still_rejected(cfg):
    code, out, err = run(*cfg, "serve", "/models/x", "--dryrun")
    assert code == 2
    assert "--dry-run" in out + err


# ---- 内置档位没模型：要说清楚补哪一条 ----


def test_builtin_profile_without_model_names_the_profile_and_the_fix(cfg):
    """``-p 通用对话 7B`` 起不来时，得说出「这个档位缺模型」并给补全命令。"""
    code, out, err = run(*cfg, "serve", "--profile", "通用对话 7B", "--dry-run")
    # 富文本会按终端宽度软换行，断言前先压平，免得测到的是换行位置
    text = " ".join((out + err).split())
    assert code == 2
    assert "通用对话 7B" in text
    assert "profile edit" in text and "--model" in text
