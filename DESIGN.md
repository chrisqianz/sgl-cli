# sgl-cli 设计文档

> SGLang 推理服务的终端控制台。参考实现：`vllm-cli 0.2.9.4`（本机
> `/Users/chrisqian/Development/vllm-cli-0.2.9/release/vllm-cli-0.2.9.4`；仓库内留了一份
> 只读副本 `third_party/vllm_cli_ref`，换机器也能对着看）
> 反馈渠道：https://github.com/chrisqianz/sgl-cli/issues
> 状态：v0.1.2 设计定稿 · 2026-12-24（随包参数表跟上 sglang 1.0.1）

---

## 1. 目标与非目标

### 1.1 目标

| # | 目标 | 验收方式 |
|---|---|---|
| G1 | 一条命令启动/停止/列出 SGLang 服务，无需记忆 `python -m sglang.launch_server` 的上百个参数 | `sgl serve --profile <name>` 拉起真实服务 |
| G2 | **多窗口实时控制台**：会话、并发、性能、日志、KV Cache、GPU 等同屏并置、各自独立刷新 | `sgl dashboard` 单屏 6+ 面板，1s 级刷新 |
| G3 | 参数/profile 可持久化、可复用、可导入导出 | `sgl profile save/list/export/import` |
| G4 | 不依赖 SGLang 版本升级：参数表由 `sglang serve --help` 运行时同步，不硬编码 | `sgl schema sync` 后新参数出现在自定义配置页 |
| G5 | 纯终端、零 GUI、可 SSH、可脚本化（`--json` 输出） | CI 里跑 `sgl status --json` |

### 1.2 非目标（v0.1 明确不做）

- **不做多模型路由代理**。vllm-cli 的 `proxy/` 是一个自研 FastAPI 网关（`proxy/server.py`），SGLang 生态已有官方 `sglang-router`，重复造轮子收益为负。sgl-cli 只做 **router/服务的管理与观测**，不做数据面。
- 不做 HuggingFace 下载管理、权重预热（preload）、Ollama 兼容层。留到后续版本。
- 不做 Web UI。终端即产品。

---

## 2. 参考项目剖析结论

### 2.1 可继承的骨架

| 参考实现 | 结论 | sgl-cli 对应 |
|---|---|---|
| `__main__.py:main()` | 先查环境 → argparse → `len(sys.argv)>1` 走 CLI，否则进交互菜单 | 沿用同一分支结构 |
| `ui/navigation.py: unified_prompt / prompt_choice` | 菜单用 `inquirer`，`prompt_choice` 返回稳定 ASCII action key（翻译不影响逻辑）—— 好设计，直接继承 | 同名同语义 |
| `config/manager.py` | `ConfigManager` 单例 + `~/.config/vllm-cli/config.yaml` + profiles/shortcuts/cache 分离 | 同结构，改 `~/.config/sgl-cli/` |
| `config/schemas.py` + `config/data/vllm_arguments.json` | 参数元数据 JSON 驱动 UI（分类、类型、重要性）—— 这是"上百参数不写死表单"的关键 | 继承，并加 `sync.py` 自动生成 |
| `errors/` `i18n/` 分包 | 分层清晰 | 继承骨架，i18n 先支持 zh/en |

### 2.2 必须改掉的缺陷（用户明确点名）

**`ui/log_viewer.py` 的 log 页面是单一日志流。** 实测证据：

- `view_full_log()`（`ui/log_viewer.py:363`）每轮 `console.clear()` 后依次 print **三个纵向堆叠的全宽 Panel**：`header_panel` / `content_panel` / `footer_panel`，然后调 `prompt_choice()` 弹 `inquirer` 列表等用户选 `↑/↓/Search/Tail/Editor`。
- 也就是说它**不是实时看板**：一次按键 → 重绘整屏 → 再阻塞在菜单上。`LogViewer` 虽有 tail 线程（`_tail_worker` `ui/log_viewer.py:190`），但 `update_from_tail()` 只在按键后被动调一次。
- 全项目只有 `ui/proxy/monitor.py` 和 `ui/server_monitor.py` 用了 `rich.layout.Layout` + `rich.live.Live`（`proxy/monitor.py:400-444` 的 `header/status/gpu/divider/models/footer` 六段纵向布局）。`server_monitor.py` 的"监控"页同样是**纯纵向单列**，且与日志页互斥——看日志就看不到指标。
- `pyproject.toml` 声明了 `textual>=0.50.0`，但 `grep -r "from textual" src/` **零命中**——是个从未使用的死依赖。

**结论**：sgl-cli 的 log 页面重写为 `ui/dashboard/` 多面板引擎，`Layout` 支持横向分栏（真正的"小窗口"网格），`Live` 常驻刷新 + 单键操控，不再把渲染阻塞在菜单上。

### 2.3 技术栈决策

**采用 `rich` + `inquirer` + `prompt_toolkit`（可选），不引入 Textual。**

| 候选 | 优 | 劣 | 决定 |
|---|---|---|---|
| `rich` Layout+Live | 与参考项目同源；无常驻事件循环，可与 `inquirer` 菜单共存；SSH 兼容；依赖轻 | 无鼠标、无原生焦点/滚动条 → 自研单键操控 | ✅ **采用** |
| `textual` | 真·widget 面板、焦点、鼠标、滚动条 | 整个 App 必须活在其事件循环里，与 `inquirer` 菜单互斥；意味着放弃参考项目的菜单式导航；依赖重；vllm-cli 自己都没用起来 | ❌ 不用（列为 v0.2 可选后端） |

单键操控自研 `ui/keys.py`：`termios`+`tty` raw mode，读一字节，解析方向键/`q`/数字，Windows 回退 `msvcrt`。这样在看板里按 `q` 返回菜单，`Tab` 切面板，`Enter` 放大，无需 inquirer 参与。

---

## 3. 总体架构

```
sgl / sgl-cli
   └─ src/sgl_cli/
      ├─ __main__.py            入口：环境自检 → argparse → CLI 模式 or 交互模式
      ├─ cli/                   parser.py (argparse) · handlers.py (每个子命令一个 handle_xxx)
      │
      ├─ config/                ① 静态知识层
      │   ├─ manager.py         ConfigManager 单例：~/.config/sgl-cli/config.yaml
      │   ├─ schemas.py         SchemaManager：读 data/*.json 得参数元数据
      │   ├─ profiles.py        ServeProfile（命名的启动参数包）
      │   ├─ sync.py            ★ 从 `sglang serve --help` 反向生成参数表
      │   └─ data/              sglang_arguments.json · argument_categories.json
      │
      ├─ server/                ② 生命周期层
      │   ├─ process.py         SGLangServer：Popen 拉起、日志落盘、PID/state、优雅停止
      │   ├─ manager.py         注册表（进程内 + 外部发现）、按端口/模型查找、stop_all
      │   ├─ client.py          SGLangClient：/health /health_generate /server_info
      │   │                     /model_info /v1/loads /metrics /flush_cache /abort_request
      │   └─ logs.py            LogTailer：后台线程 follow，产出原始行 + 结构化事件
      │
      ├─ metrics/               ③ 观测层（★ 多面板的数据底座）
      │   ├─ snapshot.py        MetricsSnapshot：一次采样的全量归一化结果
      │   ├─ sources.py         LoadsSource / PrometheusSource / LogSource / GpuSource
      │   ├─ log_parser.py      ★ 把 "Prefill batch…/Decode batch…" 解析成结构
      │   ├─ history.py         RingBuffer + 时间轴聚合 → sparkline
      │   └─ session.py         会话流水（客户端侧 + routing-key 侧）
      │
      ├─ ui/                    ④ 表现层
      │   ├─ common.py components.py sparkline.py keys.py navigation.py
      │   ├─ menu.py welcome.py
      │   ├─ server_control.py  profile_control.py system_info.py settings.py
      │   └─ dashboard/         ★★ 多窗口控制台
      │       ├─ pane.py        Pane 抽象：title/border/render(高宽) → rich Renderable
      │       ├─ panes/         sessions concurrency performance kv_cache gpu logs …
      │       ├─ layout.py      LayoutPlan：预设网格 + 运行时 focus/zoom/swap
      │       ├─ collector.py   采集线程（各 source 独立频率）→ 写 MetricsStore
      │       └─ console.py     DashboardApp：Live 循环 + 按键分发 + 状态栏
      │
      ├─ i18n/  locales/{zh,en}.json
      └─ errors/                SglCliError 层级 + @handles_errors 装饰器
```

分层规则：`ui → metrics/server → config → errors`。**单向依赖**，`config` 与 `errors` 不 import 上层。`metrics/` 不 import `ui/`（面板只读快照），因此 `sgl status --json` 与看板共用同一份数据代码。

---

## 4. 数据源：四级降级链（本设计的地基）

SGLang 各端点可用性取决于版本与启动参数，所以观测层必须是**分级降级**而不是单一依赖。

| 级 | 源 | 端点/手段 | 前置条件 | 提供什么 | 缺失时 |
|---|---|---|---|---|---|
| **L1** | `/v1/loads` | `GET /v1/loads?include=all` | **无**（内置于 http_server） | 每 DP rank 的 `LoadSnapshot`：`num_running_reqs`、`num_queue_reqs`、`num_grammar_queue_reqs`、`num_waiting_uncached_tokens`、`memory.{weight,kvcache,token_capacity}`、`token_usage`、`full_token_usage`、`swa/linear/mamba` 各类池水位、`speculative.{accept_length,accept_rate}`、disaggregation 队列 | 降 L3 |
| **L2** | `/metrics` | Prometheus 文本 | 需 `--enable-metrics`（**默认 False**） | 累计量与直方图：`sglang:num_requests_total`、`time_to_first_token_seconds`、`inter_token_latency_seconds`、`e2e_request_latency_seconds`、`queue_time_seconds`、`gen_throughput`、`cache_hit_rate`、`num_used_tokens/max_total_num_tokens`、`num_streaming_sessions`、`num_unique_running_routing_keys`、`routing_key_running_req_count`、`utilization`、`spec_accept_rate`、`scheduler_idle_seconds_total` | 相关面板显示 `n/a (--enable-metrics)` |
| **L3** | 日志解析 | tail 服务日志 | **无** | `Prefill batch`/`Decode batch` 逐批事件：`#new-seq`、`#new-token`、`#cached-token`、`#running-req`、`#queue-req`、`#pending-token`、`input/gen throughput (token/s)`、`accept len/rate`、`est. TFLOPS/s`、`est. read/write BW` | 只剩 L1 |
| **L4** | GPU | `nvidia-smi --query-gpu=` | 有驱动 | 显存、利用率、功耗、温度、SM/显存时钟 | 隐藏 GPU 面板 |

### 4.1 关键设计后果

1. **`--enable-metrics` 自动注入**：`ConfigManager.build_cli_args()` 在 `telemetry.auto_enable_metrics=true`（默认开）时补 `--enable-metrics`，并只补**一次**（幂等检查已在用户 profile 里就不加）。否则 L2 面板全灰。UI 上在 profile 编辑页明示这个隐式注入，不做"偷偷加参数"。
2. **L3 是"会话/性能"面板的活命稻草**。`/v1/loads` 给的是瞬时标量，而 `Prefill batch` 行里带 `#cached-token`（前缀命中）与 `input throughput`，`Decode batch` 行里带 `gen throughput` 与 `accept rate` —— 这些是**逐批**的，能直接喂 sparkline，且不需要任何服务端开关。
3. **诚实原则**：面板渲染时若某字段其数据源当前不可用，显示 `n/a` + 灰色 + 缺失原因（如 `需 --enable-metrics`），**绝不显示 0**。0 与未知在运维面板上是两种危险。

### 4.2 已核实的 SGLang 事实（源码 `main` @ `141f199`）

- 入口：`sglang serve`（推荐）或 `python -m sglang.launch_server`（仍支持，会 warn）。`sglang.srt.server_args.ServerArgs` 现为 dataclass，字段拆到 `srt/arg_groups/fields/*.py`（`model/parallel/schedule/memory/spec/observability/...`）。**参数集合随版本变动 → 必须运行时同步（G4）**。
- `launch_server.py` 结尾 `finally: kill_process_tree(os.getpid(), include_parent=False)` —— 子进程自清理，但 sgl-cli 仍需自己兜底 `kill_process_tree`（SIGTERM 到进程组 + 超时后强杀），因为我们要 spawn 它的父 shell。
- `/get_server_info` **已 deprecated**（`http_server.py:904` 会打 warning），应优先 `/server_info`；`/model_info` 优先于 `/get_model_info`。sgl-cli 一律用新名，仅在 404 时回退旧名。
- `/metrics` 仅在 `get_observability().enable_metrics` 为真时由 `add_prometheus_middleware(app)` 注册（`http_server.py:352`）。
- `/v1/loads` 支持 `?dp_rank=&include=core,memory,spec,lora,disagg,queues,all&format=json|prometheus`，返回 `{timestamp, version, accelerator, num_accelerators, process_start_time, loads:[...]}`。

---

## 5. ★ 核心交付：多窗口控制台 `ui/dashboard/`

### 5.1 设计目标

一屏之内，**每个小窗口各自独立**地回答一个运维问题；互相不争抢屏幕；刷新不阻塞输入；窄终端不崩。

### 5.2 面板清单（v0.1 共 9 个）

| id | 标题 | 主要回答 | 源 | 关键渲染元素 |
|---|---|---|---|---|
| `session` | 🗨 会话 | 现在谁在用、有多少在流式 | L2 `num_streaming_sessions`、`num_unique_running_routing_keys`、`routing_key_running_req_count[]`；客户端侧 `SessionLedger` | 计数 + 按 routing-key 的 Top-N 小表（key 掩码后前 8 字符 / running / total） |
| `requests` | 🧾 请求流水 | 最近完成的请求长什么样 | L3 日志 `#new-seq` 增量 + L2 `num_requests_total` 差分；sgl-cli 自带 `chat`/`bench` 客户端的会话台账 | Table：时间 · 阶段 · in · out · TTFT · ITL · 状态 |
| `concurrency` | ⚡ 并发 | 跑多少、排多少、卡在哪 | L1 `num_running_reqs`/`num_queue_reqs`/`num_grammar_queue_reqs`/`num_prealloc`/`num_transfer`/`num_retracted` | 大号 running/queue 数字 + 各队列条形图 + running sparkline |
| `throughput` | 🚀 吞吐 | token/s 与请求/s | L3 `gen throughput` / `input throughput`（逐批）；L2 `realtime_tokens_total` 差分 | 双 sparkline（in/out）+ 峰值 + 当前值 |
| `latency` | ⏱ 延迟 | TTFT / ITL / E2E / 排队 | L2 直方图 `_sum`/`_count` 求均值，`_bucket` 求 p50/p95（有则显，无则显 mean） | 四行指标 + 与 60s 前的 delta 箭头 |
| `kv_cache` | 🧊 KV Cache | 显存池还剩多少、命中如何 | L1 `token_usage`/`full_token_usage`/`memory.*`；L2 `cache_hit_rate`、`kv_used/available/evictable_tokens` | 堆叠水位条（used/evictable/free）+ 命中率环形/百分比 |
| `scheduler` | 🔧 调度器 | 有没有 CUDA Graph、是否空转 | L3 `cuda graph:` 字段 + `#pending-token`；L2 `scheduler_idle_seconds_total`、`new_token_ratio` | CUDA Graph on/off 徽标 + 逐批 prefill/decode 迷你柱状 |
| `gpu` | 🎛 GPU | 每张卡的显存/利用率/功耗 | L4 `nvidia-smi` | 每卡一行：索引 显存条 利用率条 功耗 温度 |
| `logs` | 📜 日志 | 原始输出，出事时看这里 | `LogTailer`（follow） | 级别着色 + 过滤（`/` 输入子串）+ 自动滚动/暂停 |

> **会话面板的诚实边界**：SGLang **没有**列出服务端全部在飞请求的 HTTP 端点（`/v1/loads` 只给标量）。因此"会话"面板有两个来源并明确标注：(a) 服务端真实标量（streaming sessions / routing-key 统计，需 `--enable-metrics`）；(b) sgl-cli **自己发起**的会话（`sgl chat` / `sgl bench` 写入 `SessionLedger`，含 request id、TTFT、token 数、结束状态）。面板 footer 标注 `(server) (local)` 区分二者，不假装能看到别人的请求。

### 5.3 布局引擎 `layout.py`

`rich.layout.Layout` 原生只支持 `split_column` / `split_row` 递归。要"多个小窗口"，用**行组**模型：

```python
# 一个 LayoutPlan = 若干 row，每个 row = 若干 (pane_id, weight)
LayoutPlan = list[list[tuple[str, int]]]

PRESETS: dict[str, LayoutPlan] = {
  "ops":   [[("logs", 3)], [("concurrency",1),("throughput",1),("kv_cache",1),("gpu",1)]],
  "perf":  [[("throughput",1),("latency",1)],
            [("concurrency",1),("kv_cache",1),("scheduler",1)],
            [("gpu",1),("session",1)]],
  "focus": [[("logs", 1)]],          # 单面板全屏（Enter 放大态的显式版本）
  "grid6": [[("concurrency",1),("throughput",1),("latency",1)],
            [("kv_cache",1),("session",1),("scheduler",1)],
            [("logs",1)]],
}
```

渲染规则：
- 每 row 包成 `Layout(size=<该 row 的高度>)`，row 内按 weight 横向 `split_row`；最后一 row 吃掉剩余高度（通常是 logs）。
- **最小高度保护**：终端高度 < 24 或宽度 < 80 时，自动降级为"只显示 focused 面板 + 底部一行 tab 条"，并在状态栏提示 `TERMINAL TOO SMALL`。这是必须的——rich Layout 在极小时会把 Panel 边框压成 `─` 空转，看起来像坏了。
- `Enter` 把 focused 面板变成 `zoomed`（等价 `focus` 预设但记住原 plan，`Esc` 还原）；`Tab`/`h`/`l` 轮转 focus，focus 面板边框高亮（`bright_cyan`）+ 标题加 `▸`。
- `1..9` 直选面板 id；`v` 循环预设；`m` 开关面板（勾选菜单）；`+/-` 调 focus 面板高度权重。
- 布局与开关状态存 `config.yaml` 的 `dashboard.layout` / `dashboard.enabled_panes`，下次进来还是这个样子。

### 5.4 刷新模型 `console.py` + `collector.py`

**一个 Live，多个采集频率。** 渲染 4 fps（`refresh_per_second=4`），采集按源分频：

| 线程 | 频率 | 干什么 |
|---|---|---|
| `Collector(L1)` | 1.0s | `GET /v1/loads` |
| `Collector(L2)` | 2.0s | `GET /metrics` + 解析（文本较大，别打太勤） |
| `Collector(L4)` | 2.0s | `nvidia-smi` 子进程 |
| `LogTailer` | 事件驱动 | 后台 tail，逐行推给 `log_parser`，非阻塞 |

- 所有 collector 只写 `MetricsStore`（一个带 `threading.Lock` 的容器：最新快照 + 各指标 `RingBuffer`）。**渲染线程只读、不发 IO、不等待网络** —— 这是看板不卡死的关键。参考项目 `server_monitor.py` 在 Live 循环里直接调 `get_gpu_info()`，网络/子进程慢就把整个界面拖住，这个坑必须避开。
- 采集失败 → 该源标 `stale=True` + 记录 `last_error`，面板边框转黄并在标题右侧显示 `stale 12s`，**不影响其他面板**。连续 3 次失败降级为 5s 退避。
- 主循环按键读取用 `select` 超时（0.1s），无输入时不消耗 CPU；`Ctrl-C` 与 `q` 等价退出。
- `--once` 模式：渲染一帧后退出（用于 `sgl dashboard --once --json` 做 CI 采样与截图）。

### 5.5 日志面板细节

- `LogTailer` 记 `offset`，`follow()` 用 `readline` + `os.fstat` 尺寸比较，检测**截断/轮转**（文件变小 → 重开 + 插入 `--- log rotated ---` 分隔行）。参考项目的 `LogViewer._tail_worker` 只 `seek(0,2)` 后 `readline`，不处理轮转，日志文件被 truncate 后会输出陈旧内容 —— 这里补上。
- 保留窗口：`deque(maxlen=5000)`；渲染时只取底部 `height` 行（或 `scroll_offset` 起的窗口）。
- 着色：`ERROR|CRITICAL|Traceback` → 红；`WARNING` → 黄；`INFO` 中的 `Prefill batch`/`Decode batch` → 青（这类是正常心跳，不是错误，但视觉上要有别于普通 INFO）；启动阶段的 `The server is fired up` → 绿。
- `f` 冻结/恢复自动滚动（冻结时可 `↑↓`/PgUp/PgDn 回看）；`/` 进入过滤（子串或 `re:` 前缀正则）；`c` 清屏；`y` 把可见窗口复制进剪贴板（`pyperclip` 可选，失败则落盘 `~/.local/state/sgl-cli/last-log-selection.txt`）。
- 因为 `logs` 面板与 `requests`/`throughput` 面板**共享同一个 LogTailer**（一次 read，多路消费），不会出现两个 tailer 争抢同一文件的重复读。

---

## 6. 配置层

### 6.1 落盘布局

```
~/.config/sgl-cli/
  config.yaml            全局设置（见下 schema 2.0）
  profiles.json          用户档位（只写用户改过的；内置那份随包）
  recent_models.json     最近用过的模型（菜单的模型选择器置顶它）
  usage_history.json     ★「这台机器上哪组参数真起来过」：模型 + 参数 + 成败 + 时间
  sglang_arguments.json  sgl schema sync 出来的参数表（可选，装了 sglang 才有）
  argument_overrides.json 人工覆写（分类/重要性/文案），优先级最高
  recipes_cache.json     抓下来的官方配方正文，离线也能重导
~/.config/sgl-cli/logs/  sglang-<model>-<port>-<pid>.log
~/.local/state/sgl-cli/
  state/servers.json     跨进程服务注册表（pid/port/model/logpath/started_at）
  runs/<ts>-<name>/      每次 bench/评测的产物
随包（`sgl_cli/config/data/`，只读兜底）：
  sglang_arguments.json  builtin_profiles.json  recipes_catalog.json
```

档位与**事实**分开存：`profiles.json` 是用户的意图（"我要这么起"），
`usage_history.json` 是这台机器上的结果（"这么起来过 / 没起来"）。两者混在一起
就会出现「档位里还留着上次在别的卡数上调出来的 `--tp-size`」这类说不清的脏数据。

`config.yaml` schema（`_version: "2.0"`，带 `_migrate_config`）：

```yaml
_version: "2.0"
general: { language: zh, theme: dark }
server_defaults:
  host: 127.0.0.1
  port_range: [30000, 30100]
  startup_timeout: 900          # 大模型加载慢，参考项目给的值不够用
  cleanup_on_exit: true
  auto_enable_metrics: true     # ★ 见 §4.1
  extra_args: {}
dashboard:
  layout: ops
  enabled_panes: [logs, concurrency, throughput, kv_cache, gpu]
  refresh_ms: 250
  poll_loads_ms: 1000
  poll_metrics_ms: 2000
  poll_gpu_ms: 2000
  show_units: true
ui:
  monitor_refresh_rate: 1.0
  color_enabled: true
  confirm_destructive: true
```

### 6.2 参数元数据 schema（`data/sglang_arguments.json`）

```json
{
  "model_path": {
    "cli_flag": "--model-path",
    "type": "str",
    "required": true,
    "category": "model",
    "importance": "critical",
    "default": null,
    "choices": null,
    "description": "The path of the model weights / HF repo id.",
    "aliases": ["--model"],
    "added_in": "v0.4",
    "conflicts_with": [],
    "ui": { "widget": "path-or-repo", "group": "basic" }
  }
}
```

`importance ∈ {critical, high, normal, expert}` 驱动"自定义配置"页分层展示（critical 全显、high 折叠为一组、expert 藏在 `Show advanced` 后）。这一套直接沿用参考项目 `SchemaManager` 已验证的 API：`get_arguments_by_category` / `get_ordered_categories` / `get_critical_arguments` / `get_choice_arguments`。

### 6.3 ★ `sync.py`：把参数表变成生成物

```python
def sync_schema(serve_cmd: list[str]) -> SyncReport:
    """解析 `sglang serve --help` 的 argparse 输出 → sglang_arguments.json。"""
```

- 执行 `serve_cmd + ["--help"]`（依次尝试 `sglang serve`、`python -m sglang.launch_server`），取 stdout。
- 按 `^\s*--` 切块，正则抽 `--flag` / `-f` 短名、`type=` / `{a,b,c}` choices / `default=` / help 文本首句。
- 与现存 JSON **三方合并**：保留人工维护字段（`category`、`importance`、`ui.widget`、`description` 覆写），新增参数落 `category: uncategorized` + `importance: normal` + `needs_review: true`，消失的参数**软删除**（移入 `data/deprecated.json` 而非直接删，供老 profile 迁移提示）。
- 报告：`+23 new, ~41 unchanged, -3 removed, 23 need categorising`。
- 触发：`sgl schema sync` 手动；进入"自定义配置"页时若 `cache.json.schema_synced_at` > 30 天则提示。
- **理由**：SGLang 的 `ServerArgs` 字段分布在 `arg_groups/fields/*.py` 且版本间频繁增删（本次源码核对确认）。任何硬编码的参数表都会在两周内过期，而重新编译一份 JSON 的成本 = 0。

### 6.4 Profile 模型

```python
@dataclass(slots=True)
class Profile:
    name: str
    model_path: str
    arguments: dict[str, Any] = field(default_factory=dict)  # "--tp-size" → 8（逻辑名→值）
    environment: dict[str, str] = field(default_factory=dict)  # SGLANG_* / CUDA_VISIBLE_DEVICES
    description: str = ""
    recipe: str = ""            # ★ 官方配方身份 "Qwen/Qwen3-Next#0"；重导时靠它就地更新
    builtin: bool = False
    created_at: float = ...
    updated_at: float = ...
    last_used_at: float | None = None
    use_count: int = 0
```

`recipe` 是给「一键拿官方配置」用的：同一份官方文档重导一次是**刷新**那条档位，
不是再多存一份 `official_…_v2`。手建 / 粘贴命令的档位没有稳定身份，`recipe` 为空，
同名时仍走 `_v2` 追加（不覆盖用户的东西）。

`environment` 必须是档位的一等字段而不是塞进 `arguments`：官方 MoE 卸载示例带
`SGLANG_OPT_FP8_WO_A_GEMM=1` 这类前缀，只抄参数会丢掉决定成败的开关。

内置 profile 起步 8 个：`通用对话 7B`、`通用对话 32B`、`高并发服务`、`低延迟单流`、
`MoE DeepSeek`、`投机解码 EAGLE`、`FP8 量化`、`调试排障`。`build_cli_args()` 把逻辑名按
schema 映射回 `--cli-flag`，`bool` 只发 flag 不发 `True`，`list` 展开成多值，
`dict`/复杂值走 JSON 串化（参考项目 `_normalize_json_arg` 的做法）。

---

## 7. CLI 设计

```
sgl serve  [model] [-p|--profile NAME] [--set k=v ...] [--env K=V ...] [--unset-env K ...]
                 [--dry-run] [--background] [--log-file PATH] [--wait-ready]
                 [-- <passthrough sglang args>]
sgl stop   [NAME|PORT|all] [--force] [--all-external]
sgl list | status [--json] [--watch]
sgl dashboard [PORT] [--layout ops|perf|grid6|focus] [--pane ID ...] [--once] [--json]
sgl logs   [PORT] [-f] [-n N] [--grep PAT] [--level LEVEL] [--json]
sgl profile list|show|create|edit|delete|duplicate|export|import  [NAME] [FILE]
sgl import recipes [--vendor V] | recipe ID | command "…" | file PATH [--dry-run] [--force]
sgl model  list|scan [--dir D] | rm NAME
sgl system info | doctor | gpu [--json]
sgl schema show|sync|diff|categorize [ARG]
sgl config show|set|reset
sgl lang   [zh|en]
sgl        # 无参数 → 交互菜单（主入口）
```

`sgl chat` / `sgl bench` 在 v0.1 未实现（`sgl --help` 里没有就是没做，不是漏写）：
前者等 OpenAI 兼容客户端的交互需求明确后再做，后者官方 `sglang.bench_serving` 已经够用，
重复实现收益为负。

约定（与参考项目一致的部分保留，改掉的写明）：
- 任意子命令 `--json` → 机器可读、走 stdout、日志走 stderr；**这是给脚本用的契约**，加字段不破坏兼容，删字段要升 major。
- `--dry-run` 只打印将要执行的 `sglang serve ...` 命令行，不启动。调试参数时最常用，优先级高。
- 破坏性操作（`stop --all`、`model rm`）受 `ui.confirm_destructive` 控制，输入 `yes` 而非 `y`。
- 退出码：0 成功 / 1 一般失败 / 2 参数错误 / 3 服务未就绪 / 4 环境问题（sglang 未安装）。CI 可据此分流。

---

## 8. 错误处理与 i18n

- `errors/base.py`：`SglCliError(message, *, hint=None, exit_code=1, recoverable=True)`；子类 `ConfigError` `PortInUseError` `ServerStartError` `ServerNotReadyError` `ModelNotFoundError` `SglangNotInstalledError` `HttpError` `ParseError`。
- `handlers.py` 用 `@handles_errors` 装饰：捕获 `SglCliError` → 红框 Panel 打 `message` + `hint`，返回 `False`；捕获 `Exception` → 记 traceback 到 `~/.local/state/sgl-cli/error.log` 并提示"完整堆栈见 …"。**交互模式下任何异常都不能掉出主循环**（参考项目 `__main__.py:main()` 的 try/except 兜底是对的，保留）。
- 特别地，`sglang` 启动失败要有**归因表**，把常见 stderr 片段映射成人话：
  `CUDA out of memory` → 建议降 `--mem-fraction-static` / `--max-total-tokens`；
  `ImportError: ... flashinfer` → 建议装依赖或 `--attention-backend triton`；
  `Address already in use` → 提示换端口并给出 `sgl stop <port>`；
  `UnicodeDecodeError` on tokenizer → 提示 `SGLANG_*` 与 HF token。
  这是运维 CLI 的价值密度所在，参考项目 `errors/recovery.py` 有雏形但覆盖窄。
- i18n：`locales/{zh,en}.json`，`tr(key, default, **kw)` 签名与参考项目一致（**default 即兜底英文，缺 key 不崩**）。中文优先默认 `zh`。技术术语（TP、DP、KV Cache、CUDA Graph、throughput）保留英文不译 —— 混译比不译更难查文档。

---

## 9. 测试策略

| 层 | 怎么测 | 备注 |
|---|---|---|
| `metrics/log_parser.py` | 黄金样例：抓真实 `Prefill batch`/`Decode batch` 行（含 spec 后缀、disagg 后缀、MFU 后缀、无 spec 四种变体）→ 断言字段 | **最高价值测试**。SGLang 日志格式变了要第一时间红 |
| `metrics/history.py` | 环形缓冲边界、降采样、时间窗口聚合 | |
| `config/sync.py` | 用**录制的** `sglang serve --help` 文本做 fixture，不依赖真装 sglang | 三方合并、软删除、人工字段保留 |
| `config/manager.py` | 迁移（1.x→2.0）、`build_cli_args` 类型映射、profile 导入导出往返 | |
| `ui/dashboard/layout.py` | 给定终端尺寸 → 断言生成的 row/height；小终端降级 | 纯函数，好测 |
| `ui/dashboard/panes/*` | 喂构造的 `MetricsSnapshot` → 渲染成纯文本 → 断言关键字段存在、`n/a` 出现条件正确 | 用 `Console(record=True)` |
| `server/*` | 假 httpx（`respx`）；进程管理用 `sleep` 假进程 | 不在 CI 起真 GPU 服务 |

原则：**渲染与采集解耦**（§3 单向依赖）正是为了让面板可单测 —— 不启动任何服务就能断言每个小窗口画得对不对。

---

## 10. 里程碑

| 版本 | 内容 | 状态 |
|---|---|---|
| **v0.1.0** | 骨架 + `serve/stop/list/doctor` + schema sync + profile CRUD + ★ 多窗口 dashboard（9 面板）+ `logs` | 本次交付：设计与可运行骨架 |
| **v0.1.1** | 修复：启动就绪判定与代理劫持（详见 CHANGELOG） | 已发布 |
| **v0.1.2** | 随包参数表跟上 sglang 1.0.1：改名自动转新名、doctor 提示 torch 2.15 / CUDA 13.4 | 已发布（待 tag） |
| v0.1.3 | `chat` / `bench` 客户端 + `SessionLedger` 打通 session 面板 (local) 侧 | 计划 |
| v0.1.4 | `system_info` / `settings` / `model` 页补全；归因表扩到 20 条 | 计划 |
| v0.2.0 | 面板自定义布局持久化 + 插件式面板（entry point）+ Textual 可选后端（`--ui textual`） | 计划 |
| v0.3.0 | 官方 `sglang-router` 的多实例编排与观测（**管理面，非数据面**） | 计划 |

---

## 11. 已定决策一览（详见 ADR）

1. **rich + inquirer，不引入 Textual** —— 与参考项目同源、可与菜单共存；Textual 留作 v0.2 可选后端。（ADR 001）
2. **log 页重写为多面板 dashboard，不做参考项目那样"单 Panel + 菜单阻塞"的实现。**（ADR 002）
3. **参数表由 `sglang serve --help` 运行时同步**，不硬编码。（ADR 003）
4. **观测走四级降级链**，字段无源即显 `n/a` 并标注原因，不显 0。（ADR 004）
5. **渲染线程零 IO**，采集在独立线程写 `MetricsStore`。（ADR 005）
6. **不做自研模型路由代理**，交给官方 `sglang-router`。（ADR 006）
7. **`--enable-metrics` 自动注入但显式可见**。（ADR 007）
