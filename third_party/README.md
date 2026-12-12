# third_party/vllm_cli_ref

vllm-cli 0.2.9.4 的 `src/vllm_cli` **只读参考副本**（**MIT License, © 2025 Zexi Chen**，许可证全文见 `vllm_cli_ref/LICENSE`），
不是本项目代码，不参与打包（`[tool.setuptools.packages.find] where = ["src"]`）、
不参与 lint（`ruff check src tests scripts` 不覆盖这里）、不参与测试。

放这里的原因：sgl-cli 的交互层直接以 vllm-cli 为母本移植（见 `DESIGN.md` 开头的
「参考实现」与第 11 节的 ADR 列表），移植时反复回看原文件比来回 `cd` 到别的仓库省事，
也方便 diff 核对「替换是否漏了」。

移植规则（人工执行，没有脚本）：

1. 词表替换：`vllm → sglang`、`--gpu-memory-utilization → --mem-fraction-static`、
   `proxy/` 相关的整段丢掉（见 `DESIGN.md` 不做自研代理那条 ADR）；
2. 参数名一律过 `src/sgl_cli/config/data/sglang_arguments.json`，表里没有的**不许**
   留在文案里 —— 让用户去记一个 sglang 不认的参数，等于把项目的立身之本推翻；
3. 界面文案一律走 `sgl_cli/i18n/locales/{zh,en}.json`，不许硬编码；
   漏网的用 `python scripts/audit_hardcoded.py` 抓，双语缺键用
   `python scripts/audit_locales.py` 抓。

想直接看原版：`pip download vllm-cli==0.2.9.4` 或上游仓库，这份只是省事的缓存。
