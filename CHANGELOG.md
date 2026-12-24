# 更新日志

本文件记录 sgl-cli 的版本变化，格式遵循
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循
[语义化版本](https://semver.org/lang/zh-CN/)。

版本号只有一个来源：`src/sgl_cli/__init__.py` 里的 `__version__`。
`pyproject.toml` 通过 `[tool.setuptools.dynamic] version = { attr = ... }` 读它，
**不要在两个地方分别改**。发布动作见 `RELEASE.md`。

## [Unreleased]

## [0.1.2] - 2026-12-24

随包参数表跟上 sglang 1.0.1（2026-12-22 发布）。本机装了 sglang 时
`sgl schema sync` 仍是权威来源；没装时兜底表不再误导。

### 新增

- **sglang 1.0.1 参数**：`--max-host-loras` / `--max-device-loras` /
  `--device-lora-eviction-policy`、`--dense-dwdp-size`、
  `--shared-experts-tp-size`、`--enable-priority-scheduling`、
  `--admin-api-key`、`--allow-private-media-hosts`、`--training-free-loop`、
  `--flashinfer-allreduce-fusion-backend`（随包表 45 → 55 条）。
- **弃用改名自动转新名**：`--max-loaded-loras`、`--max-loras-per-batch`、
  `--lora-eviction-policy`、`--kda-dwdp-size` 照老写法写也会编译成新名；
  `--enable-shared-experts-attn-tp` 是布尔开关、新名要整数，只提示不自动改写。
- **doctor 提示 torch 版本**：sglang ≥ 1.0.1 强制 PyTorch 2.15 / CUDA 13.4，
  torch 太旧时 `sgl system doctor` 报 warn 并给出 cu134 索引的升级命令。

### 修复

- `--schedule-policy`：去掉 1.0.1 已删的 `priority` / `dfs` / `weight`，
  补 `dfs-weight` / `lof` / `routing-key` / `hrrn` /
  `shortest-prefill-first` / `uniboost`，默认值改为上游的 `fcfs`。
- `--quantization` 补 `nvfp4_online` / `modelopt_fp8` / `modelopt_mixed` /
  `mxfp8` / `mxfp4` / `quark`；`--load-format` 补 `expert_pack`；
  `--kv-cache-dtype` 补 `nvfp4`。

## [0.1.1] - 2026-12-12

修一个会让服务「起了但永远不算起来」的启动故障。

### 修复

- **启动卡在 `startup_complete`**：sglang 起完 HTTP 后会自己回打
  `127.0.0.1:<port>/model_info` 做 warmup，而它继承的 `http_proxy` 会把本机请求
  也劫到外网代理，拿 502 后重试 120 次（约 8 分钟）再 `warmup error` 自杀；
  这期间 `POST /generate` 正常 200，但 `/ready`、`/health` 一直是 503，
  sgl-cli 于是一直显示「启动中」。现在：
  - 子进程环境强制注入 `no_proxy=127.0.0.1,localhost,::1`（保留用户已有条目，
    不碰 `http_proxy`，拉模型还要用）；
  - sgl-cli 自己的探测请求 `trust_env=False`，不再被环境里的代理劫走。
- **就绪判定**：以 `/ready` 作闸门、`/health` 作确认（`/health` 会真跑 1 token）。
  等待期间每 5 秒报一次「在等什么、已经等了多久」；`/ready` 通了但 `/health`
  迟迟不过时，30 秒后收口为「已启动」并附一条提醒，不再无限等。
- **探测一致**：看板、`sgl status`、远程状态一律 `/ready` 优先，老版本 sglang
  才退回短超时 `/health`。
- **通配监听地址**：profile 里写 `0.0.0.0` / `::` / `*` 时，探测地址归一成
  `127.0.0.1`，不再打不通。

## [0.1.0] - 2026-12-12

第一个公开版本。

### 新增

- **主菜单**：10 个入口，全部点选操作，不需要记命令；退出前会拦一次正在跑的实例。
- **看板**：单个终端里 9 个小窗口同时显示会话日志、并发与排队、吞吐/延迟指标、
  显存与温度、告警、参数命中、请求样本等；支持聚焦单窗、暂停刷新、导出快照。
- **参数表**：随包带一份精简表（45 条常用参数），可从本机 sglang 的 `--help`
  同步出全量表（实测 sglang 1.0.0 → 565 条）。表头标出条数、sglang 版本、来源；
  表过期只在体检与菜单里提醒「建议重拉」，不代替用户跑同步。
- **未知参数闸门**：启动前拿参数表核对用户手写的参数，sglang 不认的先提醒，
  而不是把服务起在半套参数上。
- **模型配置（profile）**：增删改查 + 启动时选择，改过的内置项自动成为独立副本。
- **官方配方导入**：从配方目录（按厂商/特性组织）导入到 profile。
- **参数推荐**：给模型 + 硬件，给出可编辑的参数建议。
- **本机使用历史**：记住这台机器上真正跑起来的参数，下次给建议时参考。
- **sglang 自动发现**：优先 `sys.executable` 同目录（装在 venv 里的情况），
  再退到 `PATH`；用户显式填过的路径永远优先，菜单里区分显示「自动发现 / 已手动设置」。
- **体检** `sgl system doctor`：sglang 是否可用、参数表状态、配置目录、
  端口与依赖，一次列全，有 `error` 时退出码非 0。
- **中英文界面**：`sgl lang zh|en`、`--lang`、环境变量三种途径，`--lang` 优先；
  文案全部走 `i18n`，并有门禁挡住漏翻的中文。
- **脚本友好**：`--json` 输出稳定结构，便于外部脚本消费。
- **开发门禁**：硬编码中文扫描、i18n 占位符一致性、真 pty 菜单交互检查、
  看板冒烟截图检查，四条都进了测试或 `scripts/`。

### 已知边界

- 参数表是「同步一次用一阵」：sglang 升级后如果没点「从本机 sglang 同步」，
  表里可能还留着上游已删的参数。启动路径的未知参数闸门会先提醒，不会静默启动。
- 看板按单终端 80×24 以上设计，窄终端会退化成上下堆叠。
- 只在 Linux / macOS 上实测过，Windows 未验证。
- 版本探测依赖能读到 sglang 包元数据或 `sglang version`；两者都拿不到时显示未知，
  不会把 `usage:` 之类的输出当版本号。

[Unreleased]: https://github.com/chrisqianz/sgl-cli/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/chrisqianz/sgl-cli/releases/tag/v0.1.2
[0.1.1]: https://github.com/chrisqianz/sgl-cli/releases/tag/v0.1.1
[0.1.0]: https://github.com/chrisqianz/sgl-cli/releases/tag/v0.1.0
