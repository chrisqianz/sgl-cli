"""硬编码中文门禁（``scripts/audit_hardcoded.py``）自己的回归。

门禁挂了没人看得见，就等价于没有门禁。三条：

1. 整棵树必须 0 处 —— 挂了说明要么真混进了 UI 中文，要么豁免逻辑被格式化冲掉；
2. ``# i18n-ignore`` 字据必须扛得住格式化器拆行 —— 真踩过：black 把一条语句拆成
   三行，字据留在末行，只查常量那一行就查不到标记，门禁凭空多报 2 处；
3. 把字据去掉后必须重新报出来，证明第 2 条不是「怎么都通过」的空测试。
"""

from __future__ import annotations

import importlib.util
import io
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "audit_hardcoded.py"

# sdist 可以不带 scripts/（那是开发用的门禁）。从 tar 包跑测试时整模块跳过，
# 而不是让 importlib 抛一个看不懂的 FileNotFoundError。
pytestmark = pytest.mark.skipif(
    not SCRIPT.exists(), reason="scripts/ 未随包分发（开发门禁脚本只在仓库里有）"
)

# 一条被格式化器拆成三行的语句，字据留在末行（真实形态来自 config/sync.py）
WRAPPED = '''"""fixture。"""


def match_suffix(entry):
    if entry["help"].endswith(
        ("flag", "开关")
    ):  # i18n-ignore 解析器拿中文做后缀匹配，不是 UI 文案
        return True
    return False


def leak():
    return "确定要删除吗"
'''

# 门禁报的是「仓库相对路径」，临时包搭成 src/sgl_cli/ 就是为了对上这个口径
MARKED_FINDING = "src/sgl_cli/wrapped.py:13: '确定要删除吗'"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("audit_hardcoded", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_on(module: Any, tmp_path: Path, source: str) -> tuple[int, list[str]]:
    """把门禁指向临时包，返回 (退出码, 除汇总行外的输出)。"""
    pkg = tmp_path / "src" / "sgl_cli"
    pkg.mkdir(parents=True)
    (pkg / "wrapped.py").write_text(source, encoding="utf-8")
    module.SRC = pkg

    buf = io.StringIO()
    with redirect_stdout(buf):
        code = module.main()
    return code, [ln for ln in buf.getvalue().splitlines() if not ln.startswith("硬编码中文")]


def test_gate_is_green_on_real_tree() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 0, f"门禁报出硬编码中文：\n{proc.stdout}{proc.stderr}"


def test_ignore_marker_survives_line_wrapping(tmp_path: Path) -> None:
    code, findings = _run_on(_load_module(), tmp_path, WRAPPED)

    assert code == 1, findings
    # 拆到上一行的 "开关" 靠末行字据豁免掉了，真文案照样被抓出来
    assert findings == [MARKED_FINDING], findings


def test_gate_still_reports_without_the_marker(tmp_path: Path) -> None:
    code, findings = _run_on(
        _load_module(), tmp_path, WRAPPED.replace("# i18n-ignore", "# 只是普通注释")
    )

    assert code == 1, findings
    assert len(findings) == 2, findings
    assert MARKED_FINDING in findings and any("开关" in line for line in findings), findings
