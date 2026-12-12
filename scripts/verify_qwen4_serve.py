#!/usr/bin/env python3
"""真机端到端验证：拉起 Qwen4 官方档位 → /health → /generate 冒烟 → 收尾。

为什么要做成脚本文件而不是 ssh 一行流：ssh 单引号里再套 python，bash 见到括号
就抢着解析（``syntax error near unexpected token '('`` 的来历）。文件搬过去跑，
没有引号问题；失败时把服务端错误尾巴打全，不用二次上机看日志。

用法（服务器上）::

    cd /home/chrisqian/sgl-cli && PYTHONPATH=src .venv/bin/python scripts/verify_qwen4_serve.py [--keep]

``--keep``：验证完不关服务，留给人接着玩。

退出码：0 全过 / 1 启动或冒烟失败 / 2 环境问题（导入不了 sglang、档位不存在）。
"""

from __future__ import annotations

import json
import sys
import urllib.request

PROFILE = "official_qwen4-35b-a3b-fp8"
READY_TIMEOUT = 1500.0  # 56 GiB 权重 + paged experts 宿主换页，给足 25 分钟


def print_failure_context(handle) -> None:
    if handle is None:
        return
    print("----- 服务端错误日志尾巴 -----")
    lines = handle.process.error_tail()
    for line in lines or ["(内存里没有错误输出)"]:
        print(" ", line)
    log_file = getattr(handle.process, "log_file", None)
    if log_file:
        print(f"完整日志: {log_file}")


def smoke_generate(base_url: str) -> str:
    """POST /generate 一句真话：能出 token 才算模型真的活着。"""
    body = json.dumps(
        {
            "text": "用一句话介绍你自己。",
            "sampling_params": {"max_new_tokens": 32, "temperature": 0.0},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        base_url + "/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        payload = json.loads(response.read().decode("utf-8"))
    text = payload.get("text", "")
    meta = payload.get("meta_info", {})
    print(f"[smoke] 生成 {meta.get('completion_tokens')} tokens: {text[:120].strip()!r}")
    return text


def parse_set_overrides(argv: list[str]) -> dict[str, object]:
    """``--set key=value``（可重复）：不改档位、临时覆盖单个参数用的。

    真机试参数（换页池大小、mem-fraction）不该逼人去编辑档位再撤销；值解析走
    最朴素的三条：true/false → 布尔、能转 float → 数字、其余原样是字符串。
    """
    from sgl_cli.config.schemas import normalize_flag

    overrides: dict[str, object] = {}
    for token in argv:
        if not token.startswith("--set"):
            continue
        _, _, kv = token.partition("=")
        if not kv or "=" not in kv:
            msg = f"--set 需要 key=value 形态，收到: {token!r}"
            raise SystemExit(msg)
        key, _, raw = kv.partition("=")
        value: object = raw.strip()
        if raw.strip().lower() in ("true", "false"):
            value = raw.strip().lower() == "true"
        else:
            try:
                value = float(raw.strip())
                if value.is_integer():
                    value = int(value)
            except ValueError:
                pass
        overrides[normalize_flag(key.strip())] = value
    return overrides


def main() -> int:
    argv = sys.argv[1:]
    keep = "--keep" in argv
    extra = parse_set_overrides(argv)

    try:
        import sglang
    except Exception as exc:
        print(f"FAIL: 导入 sglang 失败: {exc}")
        return 2
    print(f"sglang {sglang.__version__} ({sglang.__file__})")

    from sgl_cli.config import get_config
    from sgl_cli.server import get_server_manager

    config = get_config()
    profile = config.get_profile(PROFILE)
    if profile is None:
        print(f"FAIL: 档位 {PROFILE} 不存在")
        return 2
    print(f"profile={profile.name} model={profile.model_path}")
    arguments = {**profile.arguments, **extra}
    for key, value in arguments.items():
        mark = "  ← --set" if key in extra else ""
        print(f"  {key} = {value!r}{mark}")

    manager = get_server_manager()
    handle = None
    try:
        handle = manager.start(
            model_path=profile.model_path,
            arguments=arguments,
            environment=dict(profile.environment or {}),
            from_profile=profile.arguments,
            ready_timeout=READY_TIMEOUT,
            wait_ready=True,
            on_progress=lambda message: print(f"[progress] {message}", flush=True),
        )
    except Exception as exc:
        # manager 的失败话术自带退出码归因（_start_failure_message），照打即可
        print(f"FAIL: 启动失败: {exc}")
        return 1

    if handle is None:  # 到不了（start 要么给句柄要么抛），给类型检查器一个明确前提
        print("FAIL: 启动没返回句柄")
        return 1

    print(f"[ok] pid={handle.process.pid} base_url={handle.base_url}")
    try:
        if not handle.client.health():
            print("FAIL: /health 不通")
            print_failure_context(handle)
            return 1
        smoke_generate(handle.base_url)
    except Exception as exc:
        print(f"FAIL: 冒烟失败: {exc}")
        print_failure_context(handle)
        return 1
    finally:
        if handle is not None and not keep:
            reason = handle.stop()
            print(f"[cleanup] 已停止（{reason}）")

    print("PASS: 启动 / health / 生成 全通")
    return 0


if __name__ == "__main__":
    sys.exit(main())
