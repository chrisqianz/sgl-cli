# Qwen4-35B-A3B-FP8 真机验证（等你切换 GPU 主人）

> **2026-12-11 16:27 已验证 PASS**（`/generate` 出真话，paged experts 全程在岗）。
> 下面是复跑指南；PR 检出若重新 clone 过，先跑第 0 步的 memfd 补丁。

现状：PR #55182（Qwen4 day-0 支持）已按官方路径装进服务器 venv ——
`sglang 1.0.1.dev55182`（editable，源码在 `/home/chrisqian/sglang-src`，回退就
`uv pip uninstall sglang && uv pip install sglang==1.0.0`）。参数表已重同步
（561 条，档位 flags 全认识），dry-run argv 核对无误，档位里 speculative 已清、
paged experts 已开（`--paged-experts-host-memory-gb 57`）。

**唯一挡路的是 FreeToken**：`ft serve --served-model-name Qwen3.8-Flash-Next-FP4-Local`
（就是给对话供推理的那个服务）占着 30 GiB 显存 + 93 GiB 宿主内存。上次验证死在它手里：
torch 日志点名 `Process … has 30.05 GiB memory in use`，sglang CUDA OOM 后被自家
watchdog 杀树（exit=-9）。

## 一条龙（服务器上）

```bash
# 0. PR 检出如果重新 clone/更新过，先补 memfd 补丁（Python 3.12 必需，已打过可跳过）
cd /home/chrisqian/sgl-cli && PYTHONPATH=src .venv/bin/python scripts/patch_sglang_memfd.py

# 1. 腾卡（在你起它的那个 bash 里 Ctrl-C 最干净；或者：）
pkill -f "ft serve"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader   # 应该干净了

# 2. 验证（约 3–8 分钟：56 GiB 权重 + 57 GiB pinned 换页池；退出码 0 = 全通）
cd /home/chrisqian/sgl-cli && PYTHONPATH=src .venv/bin/python scripts/verify_qwen4_serve.py

# 想留着服务继续玩：加 --keep
# 临时试参数（不动档位）：
#   --set=--paged-experts-host-memory-gb=48
#   --set=--paged-experts-enable-disk=true
#   --set=--mem-fraction-static=0.8

# 3. 验完把推理服务拉回来（原样命令行）
cd /home/chrisqian/FreeToken && nohup .venv/bin/ft serve \
  --model /home/models/FTW-de047b8-Qwen3.8-Flash-Next-FP4-Local/ \
  --moe-strategy offload --moe-cache-auto --max-running-requests 1 \
  --kv-reserve-tokens 262144 --moe-prefill-hit-d2d --host 0.0.0.0 \
  --served-model-name Qwen3.8-Flash-Next-FP4-Local --enable-cache-report \
  > /tmp/ft-serve.log 2>&1 &
```

## 结果怎么看

- `PASS: 启动 / health / 生成 全通` → 齐活，菜单里直接启动这个档位即可。
- `FAIL: 启动失败: …` → 话术自带归因（OOM 会提示先看 `nvidia-smi` 有没有人占卡；
  架构不认识会指路升 sglang 而不是单升 transformers）。完整日志在
  `~/.config/sgl-cli/logs/sglang-30000-*.log`。
- 若 pinned 57 GiB 起不来（宿主内存紧张时），先试 `--set=--paged-experts-enable-disk=true`
  再试把池子调小；都不用改档位文件。
