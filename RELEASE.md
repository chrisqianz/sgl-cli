# 发布流程

面向下次发版的人（包括未来的自己）。所有命令在仓库根目录跑。

## 0. 版本号只有一个地方

`src/sgl_cli/__init__.py` 的 `__version__`。`pyproject.toml` 里是
`dynamic = ["version"]` + `[tool.setuptools.dynamic] version = { attr = "sgl_cli.__version__" }`，
构建时从上面那行读。**只改一处。**

改完顺手确认没有第二处硬编码版本：

```bash
git grep -n "$(grep -m1 '__version__' src/sgl_cli/__init__.py | grep -o '[0-9][0-9.]*')" \
  -- ':!CHANGELOG.md' ':!src/sgl_cli/__init__.py'
```

## 1. 发版前门禁（全绿才继续）

```bash
.venv/bin/python -m pytest              # 全量测试
.venv/bin/python -m ruff check src tests scripts
.venv/bin/python -m ruff format --check src tests scripts
.venv/bin/python scripts/audit_hardcoded.py     # 不许有没走 i18n 的中文
.venv/bin/python scripts/audit_placeholders.py  # 中英占位符必须一致
.venv/bin/python scripts/smoke_dashboard.py     # 看板 9 窗渲染无异常
.venv/bin/python scripts/check_menu_pty.py      # 真 pty 点菜单（会开子终端）
```

`scripts/` 里那几个是**门禁**不是示例脚本，红一条就别发。

## 2. 构建

```bash
rm -rf build dist src/sgl_cli.egg-info
.venv/bin/python -m build          # 产物在 dist/：wheel + sdist
```

`MANIFEST.in` 决定 sdist 带什么。它刻意带上了 `scripts/` 与 `tests/`：
`tests/test_audit_hardcoded.py`、`tests/test_i18n_placeholders.py` 是按文件路径加载
门禁脚本的，发行版打包者从 tar 包跑测试时不能整块缺失。新加数据目录记得同步加进去。

## 3. 干净环境验证（这步别省）

装到一次性 venv 里跑，能抓到「本地开发环境侥幸能跑」的问题：

```bash
python3 -m venv /tmp/sgl_rel && /tmp/sgl_rel/bin/pip install -q dist/*.whl
/tmp/sgl_rel/bin/sgl --version
/tmp/sgl_rel/bin/sgl --help | head -3
/tmp/sgl_rel/bin/sgl --config-dir /tmp/sgl_rel_cfg system doctor
```

预期：版本号正确、`--help` 正常、体检里除「sglang 未安装」外没有别的 `✗`。

sdist 也要能装能测（Python 版本下限就靠这里兜）：

```bash
uv venv --python 3.10 /tmp/sgl_rel_s    # 或 python3.10 -m venv
uv pip install -q -p /tmp/sgl_rel_s/bin/python "dist/sgl_cli-*.tar.gz[dev]"
tar -xzf dist/sgl_cli-*.tar.gz -C /tmp/ && cd /tmp/sgl_cli-* && /tmp/sgl_rel_s/bin/python -m pytest
```

`requires-python` 写的是 **>=3.10**，因为代码用了 `@dataclass(slots=True)`（3.10 才有）。
以后要下调下限，先在 3.9 上把上面这段跑通再说。

## 4. 提交 + 打标签

```bash
git status --porcelain        # 应当只剩 dist/、build/（都被 .gitignore 挡着）
git add -A && git commit -m "release: v0.1.0"
git tag -a v0.1.0 -m "sgl-cli 0.1.0"
git push origin main --follow-tags
```

标签推上去后 `.github/workflows/release.yml` 会自己构建并把 wheel / sdist 挂到
GitHub Release 上。等它绿：

```bash
gh run watch --exit-status || gh run view --log-failed | tail -40
```

## 5. PyPI（可选，目前**尚未发布**）

PyPI 上 `sgl-cli` 这个名字当前没被占用。要发的话两条路：

- **trusted publishing**（推荐，仓库里不留 token）：
  1. 在 PyPI 建项目 `sgl-cli`（只是占名，不传件）；
  2. 在本仓库 Settings → Deployments → Environments 建一个名为 `pypi` 的环境；
  3. 到 PyPI 项目页 Add a new pending publisher，选 GitHub，填仓库
     `chrisqianz/sgl-cli`、workflow 名 `release.yml`、环境名 `pypi`；
  4. 在 Settings → Secrets and variables → Actions → **Variables** 新建
     `PYPI_PUBLISH` = `true`。
  下次推 `v*` 标签时 `pypi` job 就会跑（`if: vars.PYPI_PUBLISH == 'true'`，
  默认没这个变量 = 不发）。正式发之前先把 PyPI 换成 TestPyPI 跑一遗：
  把 workflow 里 `pypa/gh-action-pypi-publish` 加一行
  `with: { repository-url: https://test.pypi.org/legacy/ }`，验证完再删。
- **API token**：PyPI 建 token 存成仓库 secret `PYPI_TOKEN`，把 `pypi` job 里的
  `id-token: write` 换成使用 `username: __token__` / `password: ${{ secrets.PYPI_TOKEN }}`。
  先在 TestPyPI 上跑一遍再发正式。

发成功后，把 `README.md` 安装段里那句「PyPI 上发布之后可以直接 `pip install sgl-cli`」
改成真正的 `pip install sgl-cli`，并补一行 PyPI 徽章。

## 6. 发完收尾

- `CHANGELOG.md`：把 `[Unreleased]` 下的内容挪进新版本号段，补日期，更新底部对比链接。
- GitHub Release 的正文用 CHANGELOG 对应那一段，别另写一套。
- 记录本次发版：`gh release view v<版本>` 确认附件有两个文件（wheel + sdist）。
