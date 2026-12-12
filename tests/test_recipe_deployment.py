"""新一代 cookbook（Deploy 面板式文档）的配方导入。

回归背景（真机）：``sgl import Qwen/Qwen4-35B-A3B`` 只得到一句
「在 docs/cookbook/... 里没找到 sglang 启动命令」。那份文档正文里**确实一条命令都
没有** —— 参数在 ``import { config } from "/src/snippets/configs/Qwen/qwen4.jsx"``
的 ``cells`` 数组里，由 ``_deployment.jsx`` 现场拼给用户看。老抽取器只认
```` ``` ```` 块里的 ``launch_server`` / ``sglang serve``，于是核心路径整条断掉。

这些用例不打网络：snippet 用真形状的假数据。
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from sgl_cli.config import recipes as R

DOC_WITH_PANEL = """---
title: Qwen4-35B-A3B
---

## Deployment

Pick your hardware, checkpoint precision, and strategy to generate a launch command.

import { Deployment } from "/src/snippets/_deployment.jsx";
import { config }     from "/src/snippets/configs/Qwen/qwen4.jsx";

<Deployment config={config} />
"""

SNIPPET = """
export const config = {
  modelName: "Qwen4-35B-A3B",
  hardware: [
    { id: "rtx5090", label: "RTX 5090", vram: "32GB", vendor: "blackwell" },
    { id: "gpu-16gb", label: "16 GB GPU (Experimental)", vram: "64 GB host RAM" },
  ],
  matchDims: [
    { id: "variant", title: "Model Variant", options: [
      { id: "35b-a3b", label: "35B-A3B" },
    ]},
    { id: "quant", title: "Quantization", options: [
      { id: "bf16", label: "BF16" },
      { id: "fp8", label: "FP8", disabled: (s) => s.hw === "810e" },
    ]},
    { id: "strategy", title: "Strategy", options: [
      { id: "none", label: "None" },
      { id: "mtp", label: "MTP" },
    ]},
  ],
  modelNames: {
    "35b-a3b|bf16": "Qwen/Qwen4-35B-A3B",
    "35b-a3b|fp8": "Qwen/Qwen4-35B-A3B-FP8",
  },
  placeholders: {
    HOST_IP:   { target: "command", label: "Bind host", default: "0.0.0.0" },
    PORT:      { target: "command", label: "Bind port", default: "30000" },
    NODE0_IP:  { target: "command", label: "Head node IP", default: "<node0-ip>" },
    NPU_PY:    { target: "command", label: "SGLang python dir", default: "/path/to/sglang/python" },
  },
  cells: [
    {
      match: { hw: "rtx5090", variant: "35b-a3b", quant: "fp8", strategy: "mtp" },
      nnodes: 1,
      verified: true,
      env: ["SGLANG_USE_AITER=1", "NOT_AN_ENV"],
      flags: [
        "--model-path {{MODEL_NAME}}",
        "--trust-remote-code",
        "--tp 1",
        '--json-args {"a": 1}',
        "--chat-template-kwargs {\\"enable_thinking\\": false}",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "rtx5090", variant: "35b-a3b", quant: "fp8", strategy: "none" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: ["--model-path {{MODEL_NAME}}", "--trust-remote-code", "--tp 1"],
    },
    {
      match: { hw: "h200", variant: "35b-a3b", quant: "bf16", strategy: "none" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: ["--model-path {{MODEL_NAME}}", "--tp 8", "--npu-python-dir {{NPU_PY}}"],
    },
    {
      // 官方还没验证的一格，带注意事项
      match: { hw: "gpu-16gb", variant: "35b-a3b", quant: "nvfp4", strategy: "dflash2" },
      nnodes: 1,
      verified: false,
      warn: "DFlash2 needs a change that is not in the published image yet.",
      env: [],
      flags: ["--model-path {{MODEL_NAME}}", "--tp 1"],
    },
    {
      match: { hw: "h200", variant: "35b-a3b", quant: "fp8", strategy: "mtp" },
      nnodes: 2,
      verified: true,
      env: [],
      flags: ["--model-path {{MODEL_NAME}}", "--tp 16", "--dist-init-addr {{NODE0_IP}}:20000"],
    },
  ],
};
"""


def cells() -> list[R.DeploymentCell]:
    return R.extract_deployment(SNIPPET)


def cell_for(hw: str, quant: str) -> R.DeploymentCell:
    return next(c for c in cells() if c.dims.get("hw") == hw and c.dims.get("quant") == quant)


# --------------------------------------------------------------------- 解析格子


def test_cells_are_parsed() -> None:
    parsed = cells()
    assert len(parsed) == 4, "多机那一格（nnodes: 2）不该进来"


def test_model_name_resolves_per_checkpoint() -> None:
    assert "--model-path Qwen/Qwen4-35B-A3B-FP8" in cell_for("rtx5090", "fp8").command
    assert "--model-path Qwen/Qwen4-35B-A3B " in cell_for("h200", "bf16").command + " "


def test_host_and_port_placeholders_are_dropped() -> None:
    """``{{HOST_IP}}`` / ``{{PORT}}`` 由 sgl-cli 的配置注入，不冻进档位。"""
    command = cell_for("rtx5090", "fp8").command
    assert "--host" not in command and "--port" not in command
    assert "{{" not in command and "}}" not in command


def test_stub_default_flag_is_dropped() -> None:
    """默认值是 ``/path/to/…`` 这种占位的 flag 直接丢掉：填进去必挂。"""
    assert "--npu-python-dir" not in cell_for("h200", "bf16").command


def test_environment_is_prefixed_like_the_official_docs() -> None:
    cell = cell_for("rtx5090", "fp8")
    assert cell.env == {"SGLANG_USE_AITER": "1"}  # NOT_AN_ENV 不是 K=V，丢掉
    assert cell.command.startswith("SGLANG_USE_AITER=1 sglang serve ")


def test_braces_inside_flag_values_survive() -> None:
    """数括号的解析器不能被 JSON 值里的 ``{`` 带跑，转义也得还原。"""
    cell = cell_for("rtx5090", "fp8")
    assert "--json-args '{\"a\": 1}'" in cell.command  # 带空格的值被引起来
    assert '\\"' not in cell.command  # JS 转义已还原
    profile = R.profile_from_command(cell.command, source="x")
    assert profile.arguments["--json-args"] == '{"a": 1}'
    assert profile.arguments["--chat-template-kwargs"] == '{"enable_thinking": false}'


def test_label_uses_panel_names() -> None:
    assert cell_for("rtx5090", "fp8").label() == "RTX 5090 · 35B-A3B · FP8 · MTP"
    # 显示名藏在 matchDims 的 options 里，得一层层进去取；取不到才退化成大写 id
    none_cell = next(
        c for c in cells() if c.dims.get("hw") == "rtx5090" and c.dims["strategy"] == "none"
    )
    assert none_cell.label() == "RTX 5090 · 35B-A3B · FP8 · None"


def test_unverified_cell_keeps_warning_and_flag() -> None:
    cell = next(c for c in cells() if not c.verified)
    assert cell.warn.startswith("DFlash2")
    assert "not verified" not in cell.command  # 说明进档位描述，不进命令


def test_identity_is_dimension_based() -> None:
    cell = cell_for("rtx5090", "fp8")
    assert cell.identity() == "hw=rtx5090|quant=fp8|strategy=mtp|variant=35b-a3b"
    assert cell.identity() != cell_for("h200", "bf16").identity()


def test_parsed_command_becomes_a_real_profile() -> None:
    profile = R.profile_from_command(cell_for("rtx5090", "fp8").command, source="x")
    assert profile.model_path == "Qwen/Qwen4-35B-A3B-FP8"
    assert profile.arguments["--tp"] == 1
    assert profile.arguments["--trust-remote-code"] is True
    assert profile.arguments["--json-args"] == '{"a": 1}'
    assert profile.environment == {"SGLANG_USE_AITER": "1"}


# ------------------------------------------------------------------- 挑哪些格子


def test_select_prefers_local_gpu() -> None:
    selected, basis = R.select_cells(cells(), device_names=["NVIDIA GeForce RTX 5090 D"])
    assert basis == "gpu"
    assert [c.dims["hw"] for c in selected] == ["rtx5090", "rtx5090"]
    assert {c.dims["strategy"] for c in selected} == {"mtp", "none"}


def test_select_falls_back_to_verified_and_dedupes() -> None:
    """本机卡不在官方表里时：只导验证过的，并按（精度 × 策略）去重。"""
    selected, basis = R.select_cells(cells(), device_names=["NVIDIA GeForce RTX 4090"])
    assert basis == "verified"
    assert {(c.dims["quant"], c.dims["strategy"]) for c in selected} == {
        ("fp8", "mtp"),
        ("fp8", "none"),
        ("bf16", "none"),
    }


def test_select_returns_all_when_nothing_verified() -> None:
    parsed = [c for c in cells() if not c.verified]
    selected, basis = R.select_cells(parsed, device_names=[])
    assert basis == "all" and len(selected) == 1


def test_select_caps_the_result() -> None:
    selected, _basis = R.select_cells(cells(), device_names=[], limit=1)
    assert len(selected) == 1


def test_select_handles_empty_input() -> None:
    assert R.select_cells([], device_names=["x"]) == ([], "all")


# ------------------------------------------------------------- 跟着 import 取正文


class _Response:
    def __init__(self, payload: object) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> object:
        return self._payload


class _Client:
    """假 GitHub：按 path 回内容，未知路径抛错（当作 404）。"""

    def __init__(self, files: dict[str, str]) -> None:
        self.files = files
        self.requested: list[str] = []

    def get(self, url: str, *, params=None, headers=None):  # noqa: ANN001, ANN002, ANN003
        self.requested.append(url)
        path = (params or {}).get("path") or url.rsplit("contents/", 1)[-1]
        if path not in self.files:
            raise RuntimeError(f"404 {path}")
        content = base64.b64encode(self.files[path].encode()).decode()
        return _Response({"content": content})


def _fetcher(files: dict[str, str]) -> tuple[R.RecipesFetcher, _Client]:
    client = _Client(files)
    return R.RecipesFetcher(client=client), client


def test_fetch_follows_the_deployment_import() -> None:
    fetcher, client = _fetcher(
        {
            "docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx": DOC_WITH_PANEL,
            "docs/src/snippets/configs/Qwen/qwen4.jsx": SNIPPET,
        }
    )
    recipe = fetcher.fetch("Qwen/Qwen4-35B-A3B")
    assert recipe.title == "Qwen4-35B-A3B"
    assert len(recipe.cells) == 4
    assert len(recipe.commands) == 4
    assert any("qwen4.jsx" in call for call in client.requested), "该跟着 import 去取 snippet"


def test_fetch_without_static_commands_and_no_snippet_is_explained() -> None:
    fetcher, _client = _fetcher(
        {"docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx": DOC_WITH_PANEL}
    )
    with pytest.raises(R.RecipeError) as excinfo:
        fetcher.fetch("Qwen/Qwen4-35B-A3B")
    message = str(excinfo.value.message) + str(excinfo.value.hint)
    assert "Deploy" in message
    assert "qwen4.jsx" in message  # 说得出命令到底在哪个文件


def test_ordinary_document_still_uses_fences() -> None:
    """老式文档（正文里就是 ``` 块）不该被 Deploy 面板那条路影响。"""
    doc = "# x\n\n```bash\npython3 -m sglang.launch_server --model-path /m --tp-size 2\n```\n"
    fetcher, _client = _fetcher({"docs/cookbook/autoregressive/Qwen/Old.mdx": doc})
    recipe = fetcher.fetch("Qwen/Old")
    assert recipe.commands == ["python3 -m sglang.launch_server --model-path /m --tp-size 2"]
    assert recipe.cells == []


def test_local_markdown_with_panel_says_why() -> None:
    """本地文件导不了面板式文档时，得说清原因并给出可用的替代命令。"""
    with pytest.raises(R.RecipeError) as excinfo:
        R.profiles_from_markdown(DOC_WITH_PANEL, source="Qwen4.mdx")
    assert "Deploy" in str(excinfo.value.message)
    assert "sgl import recipe" in str(excinfo.value.hint)


# ----------------------------------------------------------------------- CLI 层


class _FakeFetcher:
    def __init__(self, recipe: R.Recipe) -> None:
        self._recipe = recipe

    def fetch(self, recipe_id: str) -> R.Recipe:  # noqa: ARG002
        return self._recipe


def _run_cli(monkeypatch, tmp_path: Path, *, gpu_names: list[str]) -> tuple[int, str]:
    import io
    from contextlib import redirect_stdout

    from sgl_cli.cli import main

    recipe = R.Recipe(
        id="Qwen/Qwen4-35B-A3B",
        kind="cookbook",
        source_path="docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx",
        title="Qwen4-35B-A3B",
        commands=[c.command for c in cells()],
        cells=cells(),
    )
    monkeypatch.setattr(
        "sgl_cli.cli.commands.import_cmds.RecipesFetcher", lambda **kw: _FakeFetcher(recipe)
    )
    monkeypatch.setattr("sgl_cli.config.recommend.detect_gpu_names", lambda: gpu_names)
    out = io.StringIO()
    with redirect_stdout(out):
        code = main(
            [
                "--config-dir",
                str(tmp_path / "cfg"),
                "--lang",
                "en",
                "import",
                "recipe",
                "Qwen/Qwen4-35B-A3B",
                "--json",
            ]
        )
    return code, out.getvalue()


def test_cli_imports_only_the_matching_hardware(monkeypatch, tmp_path) -> None:  # noqa: ANN001
    code, out = _run_cli(monkeypatch, tmp_path, gpu_names=["NVIDIA GeForce RTX 5090 D"])
    assert code == 0, out
    saved = json.loads(out)["saved"]
    assert len(saved) == 2  # 本机卡的两格（MTP 与不开投机）
    profile = saved[0]["profile"]
    assert profile["model_path"] == "Qwen/Qwen4-35B-A3B-FP8"
    assert profile["environment"] == {"SGLANG_USE_AITER": "1"}
    assert "--host" not in json.dumps(profile)
    # 就地更新用的身份是维度，不是列表下标
    assert (
        profile["recipe"] == "Qwen/Qwen4-35B-A3B#hw=rtx5090|quant=fp8|strategy=mtp|variant=35b-a3b"
    )
    assert "RTX 5090" in profile["description"]
    assert "verified upstream" in profile["description"]


def test_cli_keeps_cells_that_share_a_checkpoint(monkeypatch, tmp_path) -> None:  # noqa: ANN001
    """同一份权重的两格必须留下两个档位，名字也得区分开。

    真机踩过：官方 RTX 5090 那两格（NVFP4 × MTP / DFlash2）模型路径相同 → 档位名相同
    → 一批下去后一条盖掉前一条，用户只看到一条，也没有任何报错。
    """
    code, out = _run_cli(monkeypatch, tmp_path, gpu_names=["NVIDIA GeForce RTX 5090 D"])
    assert code == 0, out
    items = json.loads(out)["saved"]
    assert [item["profile"]["name"] for item in items] == [
        "official_qwen4-35b-a3b-fp8",
        "official_qwen4-35b-a3b-fp8-none",
    ]
    assert len({item["profile"]["recipe"] for item in items}) == 2


def test_distinguish_names_uses_strategy_then_numbering() -> None:
    parsed = [c for c in cells() if c.dims.get("hw") == "rtx5090"]
    profiles = [R.profile_from_command(c.command, source="x") for c in parsed]
    assert len({p.name for p in profiles}) == 1, "同一份权重，官方名字本来就撞在一起"
    R.distinguish_names(parsed, profiles)
    assert [p.name for p in profiles] == [
        "official_qwen4-35b-a3b-fp8",
        "official_qwen4-35b-a3b-fp8-none",
    ]


def test_cli_imports_verified_set_for_unknown_gpu(monkeypatch, tmp_path) -> None:  # noqa: ANN001
    code, out = _run_cli(monkeypatch, tmp_path, gpu_names=["NVIDIA GeForce RTX 4090"])
    assert code == 0, out
    saved = json.loads(out)["saved"]
    assert len(saved) == 3  # 官方验证过的三格（第四格官方未验证，不进来）
    assert all("verified upstream" in item["profile"]["description"] for item in saved)
