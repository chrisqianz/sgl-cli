# sgl-cli

[![CI](https://github.com/chrisqianz/sgl-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/chrisqianz/sgl-cli/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/chrisqianz/sgl-cli)](https://github.com/chrisqianz/sgl-cli/releases/tag/v0.1.0)
[![License](https://img.shields.io/github/license/chrisqianz/sgl-cli)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%E2%80%93%203.13-blue)](https://pypi.org/project/sgl-cli/)

SGLang 推理服务的终端控制台：**服务生命周期管理** + **多窗口实时观测**（告警 / 会话 / 并发 / 吞吐 / KV Cache / GPU / 调度器 / 延迟 / 日志）。

- 一个命令起服务、停服务、看日志，不用记 `python -m sglang.launch_server` 的一长串参数
- 看板不是单一日志流，而是 **9 个可聚焦的小窗口**，同一屏同时回答「有没有事、谁在跑、并发多少、跑多快、显存还剩多少」
- 模型参数表从本机 `sglang --help` 同步，`--set` 时做类型转换与拼写纠错
- 中文 / 英文界面，`--json` 纯机器输出，适合脚本和 CI

反馈与问题：**https://github.com/chrisqianz/sgl-cli/issues**

---

## 安装

```bash
git clone https://github.com/chrisqianz/sgl-cli && cd sgl-cli
python -m venv .venv && source .venv/bin/activate
pip install "."               # 只跑不改代码；改代码用 pip install -e ".[dev]"
```

装完有两个等价命令：`sgl` 与 `sgl-cli`。PyPI 上发布之后可以直接
`pip install sgl-cli`（发布流程见 `RELEASE.md`，版本记录见 `CHANGELOG.md`）。

要求 Python ≥ 3.10（3.10、3.12、3.15 实测通过），依赖 `rich` / `inquirer` / `httpx` / `PyYAML` / `psutil`。
被管理的机器上需要可运行的 `sglang`（`sgl system doctor` 会替你检查）。

## 快速开始

```bash
sgl                                   # 不带命令 → 交互式菜单
sgl serve -p 通用对话-7B                # 用已保存的模型配置启动，等到就绪再返回
sgl dashboard                         # 打开多窗口看板
sgl logs -f --level warning           # 只看 warning 以上的日志并持续跟踪
sgl stop                              # 停掉最近启动的那个服务
```

连别人已经起好的服务：

```bash
sgl dashboard 30000
sgl dashboard --url http://10.0.0.8:30000
sgl list --json | jq '.servers[].port'
```

---

## 命令一览

| 命令 | 作用 | 常用参数 |
| --- | --- | --- |
| `sgl` / `sgl menu` | 交互式主菜单（默认入口），见下面「主菜单」 | — |
| `sgl serve <模型>` | 启动服务并等待就绪 | `-p/--profile`、`--port`、`--host`、`--set k=v`、`--`（透传）、`--dry-run`、`--background`、`--dashboard` |
| `sgl stop [端口]` | 停止服务 | `--all`、`--force` |
| `sgl list` / `sgl status` | 列出在跑的服务 | `--watch`、`--json` |
| `sgl dashboard [端口]` | 多窗口看板 | `--url`、`--layout`、`--pane`、`--logs-path`、`--refresh-ms`、`--history`、`--once` |
| `sgl logs [端口]` | 查看 / 跟踪日志 | `-n`、`-f`、`--grep`、`--level`、`--raw`、`--logs-path` |
| `sgl profile …` | 模型配置管理 | `list` / `show` / `create` / `edit`（`--set`、`--env`、`--unset-env`、`--unset`）/ `delete` / `duplicate` / `export` / `import` |
| `sgl import …` | 官方启动配方 → 档位 | `recipes [--vendor]` / `recipe <id>` / `command "…"` / `file <文档>` |
| `sgl model …` | 本地模型 | `list` / `scan --dir` / `rm` |
| `sgl config …` | 读写配置 | `show` / `set` / `unset` / `reset` / `path` |
| `sgl schema …` | sglang 参数表 | `show <参数>` / `list` / `groups` / `sync` / `diff` |
| `sgl system …` | 环境与依赖 | `info` / `gpu` / `doctor` |
| `sgl lang …` | 界面语言 | `list` / `set zh\|en` |

全局开关：`--json`（可前置也可后置：`sgl --json list` 与 `sgl list --json` 等价）、`--lang zh|en`、`--config-dir DIR`、`--version`。

任何错误都带 `hint`：说清下一步该做什么，并给出非零退出码供脚本分流。

---

## 主菜单

不带命令直接敲 `sgl` 就是主入口。这一屏的形状对齐 vllm-cli：先打一次**主页面**
（块字符字标 + 副标题 + 版本 + GPU / 系统面板），然后是一个**任务式**的方向键单选：

| 菜单项 | 干什么 |
| --- | --- |
| `运行中的服务 (n)` | 仅在有服务在跑时出现在**顶部**：挑一个 → 日志动作 / 停掉，或去列表、再起一个 |
| 快速启动 | 选模型（最近用的 / 档位里的 / 扫本机缓存 / 手输）+ 端口，按模型规模和 GPU 显存**给一组建议参数**，打印将要执行的命令并确认，然后起服务等就绪 |
| 用档位启动 | 选已保存的档位（`sgl profile`）起服务；内置档位没模型时当场让你挑一个并存下来 |
| 档位管理 | 列出档位 → 就地启动 / 改参数（参数表单）/ 改环境变量 / 设置模型 / 复制 / 删除 |
| 自定义参数 | 按分组浏览参数表编辑参数（布尔三态、choice 列表、数字校验、已设项可选「取消设置」），先给建议参数再微调，回显真实 argv 后启动 |
| 导入官方配方 | 按厂商翻 sglang 官方 cookbook、挑特性文档，或粘贴一条官方命令 → 存成可启动档位 |
| 实时看板 | 打开下面那个多窗口看板；没在服务就先问要不要起一个 |
| 模型管理 | 最近用过的模型 / 扫本机 HuggingFace 缓存 / 删除最近记录 |
| 系统信息 | 概览 / GPU 明细 / 环境体检（`doctor`）/ 参数表（查常用项、查单条、从本机 sglang 同步） |
| 设置 | 选中即改，改完回列表，共 9 项 + 恢复默认 |
| 退出 | 说一声再见再走 |

几个刻意的取舍：

- 菜单项是**任务**而不是子命令名，跟 vllm-cli 的 Quick Serve / Serve with Profile /
  Serve with Custom Config 一一对位；vllm-cli 的 Multi-Model Proxy 与 Weight Cache
  Preload 在 sglang 侧没有对应物，那两个位置放的是本项目的旗舰：多窗口看板。
- 选项显示的是译文、返回的是稳定动作键，所以切语言不会把流程分发切坏。
- 菜单只做「选什么」，真正干活的是各 `cmd_*`：菜单里看到的和脚本里跑的是同一套行为，
  不存在「菜单版」和「CLI 版」分叉。
- 每一层都能返回：`↑`/`↓` 选、`Enter` 确认，列表末尾的「← 返回」回上一层，
  `Ctrl-C` 同样收敛成返回，不会把你困在一屏里。

**日志动作屏**（运行中的服务 → 日志）对齐 vllm-cli 的 Log Options：
显示完整日志 / 最近 50 行 / 最近 100 行 / 用外部编辑器打开（`$EDITOR`）/ 显示日志文件路径。

**设置屏**9 项：默认主机、默认端口、`sglang` 可执行文件、自动注入 `--enable-metrics`、
删除前确认、默认布局、刷新间隔（毫秒）、显示 GPU 窗口、语言。改的是配置目录里的
`config.yaml`（具体位置跑 `sgl config path` 看，默认 `~/.config/sgl-cli`），
下次 `sgl serve` / `sgl dashboard` 直接生效，不是只对这一轮有效。

---

## 看板：9 个小窗口

| 窗口 | 看什么 | 最小尺寸 |
| --- | --- | --- |
| `alerts` | 当前异常清单：服务停了、`/loads` 出错或降级、metrics 未开、排队积压、KV 吃紧 / 打满、请求被撤回、命中率偏低、GPU 打满或掉卡；无异常时给「一切正常」+ 关键数字 | 30×4 |
| `session` | 当前会话：状态、已用时长、累计 token、阶段 | 34×7 |
| `concurrency` | 并发数、运行中 / 等待 / 未分发请求、趋势折线 | 26×6 |
| `throughput` | token/s、请求/s、prompt 与 generation 吞吐 | 30×6 |
| `kv_cache` | KV Cache 占用率、token 池使用、命中率 | 26×6 |
| `gpu` | 每张卡的利用率与显存（多卡分行） | 26×6 |
| `scheduler` | prefill / decode 批次节律、队列分桶、引擎自报的 gen t/s | 28×6 |
| `logs` | 结构化日志，按级别着色，可滚动可过滤 | 40×8 |
| `latency` | TTFT / TPOT / E2E 分位延迟 | 34×5 |

**按键**

| 键 | 作用 | 键 | 作用 |
| --- | --- | --- | --- |
| `tab` / `shift+tab` | 切换焦点窗口 | `1`–`9` | 直接跳到第 N 个窗口 |
| `j` / `k` | 日志上下滚动 | `g` / `G` | 跳到顶部 / 底部 |
| `/` | 过滤日志 | `c` | 清空日志窗口 |
| `f` | 冻结 / 恢复滚动 | `p` | 暂停 / 恢复刷新 |
| `r` | 立刻重采一帧 | `L` | 循环切换布局 |
| `o` | 显示 / 隐藏当前窗口 | `m` | 打开菜单 |
| `:` | 命令面板 | `v` | 查看窗口崩溃详情 |
| `?` | 帮助 | `q` / `Ctrl-C` | 退出 |

**布局预设**（`--layout`，或看板里按 `L`）

- `grid`：全部 9 个窗口，多列铺开
- `ops`：`alerts` + `session` + `concurrency` + `scheduler` + `logs`，看「谁在跑」
- `perf`：`alerts` + `throughput` + `kv_cache` + `gpu` + `latency`，看「跑多快」
- `focus`：全窗口单列档，窄终端友好

`alerts` 四个布局里都在 —— 一个布局把告警窗口剔掉等于把“出事了”这件事藏起来。

只开指定窗口：`sgl dashboard --pane session --pane logs`。窗口开关与格子位置在退出时写回 `config.yaml` 的 `ui.dashboard.panes`，下次启动保持一致；布局预设是一次性的，不会写进配置。

**数据从哪来**（每个数字都能追到具体字段，不靠猜）

| 来源 | 拿什么 | 备注 |
| --- | --- | --- |
| `GET /v1/loads` | `num_running_reqs` / `num_waiting_reqs` / `num_unreceived_reqs`、`queues`（waiting / grammar / paused / retracted / prealloc_ready）、`num_used_tokens`、`max_total_num_tokens`、`token_usage`、`memory.*`、`gen_throughput`、`cache_hit_rate`、`utilization` | 等待队列在 `queues` 分节里，顶层**没有** `num_queue_reqs`；引擎用 msgspec `omit_defaults`，值为 0 的字段直接不发，所以缺字段是常态而不是报错 |
| `GET /metrics` | 计数器与直方图（需服务端 `--enable-metrics`） | 速率是我们对计数器做差分算出来的；直方图只取 `_sum` / `_count` 算均值 |
| 引擎日志文件 | batch / 里程碑 / 告警行 | 见下面「日志从哪来」 |
| `nvidia-smi` / ROCm | 每张卡的利用率与显存 | 非 NVIDIA 环境该窗口自己会说不支持 |

`gen_throughput` / `cache_hit_rate` / `utilization` 是引擎自报的瞬时值，只用来**对账**我们自己的差分口径，两者差得远时以累计量差分为准（计数器单调，口径更硬）。

**日志从哪来**

sglang **没有** `/logs` 接口 —— 日志只进进程的 stdout。所以：

- 用 `sgl serve` 起的服务：日志本来就重定向到了文件，看板的日志窗口自动尾读，无需参数。
- 连**别人起的服务端**（`sgl dashboard --url http://host:30000`）：得告诉我们去哪个文件尾读，
  否则日志窗口会直接告诉你「没有日志来源」而不是谎称空闲：

  ```bash
  # 服务端上把日志落盘（systemd 用 StandardOutput=file:… 也行）
  python -m sglang.launch_server --model-path … > /var/log/sglang/engine.log 2>&1

  sgl dashboard --url http://192.168.1.20:30000 --logs-path /var/log/sglang/engine.log
  sgl logs --logs-path /var/log/sglang/engine.log -f --grep ERROR
  ```

  日志文件读不了（不存在 / 没权限）时，日志窗口会把具体错误显示在那儿，其他窗口照常刷新。

想加自己的窗口：在 `src/sgl_cli/ui/dashboard/panes/` 写一个 `render(ctx)`，在 `panes/__init__.py` 的 `_SPECS` 加一行，再在 `registry.DEFAULT_CELLS` 给个格子——`app.py` 不用改。单个窗口渲染崩溃不会拖垮整个看板，按 `v` 看它的堆栈。

> 吞吐 / KV / 延迟类指标需要服务启动时带 `--enable-metrics`，否则相关窗口会明确提示数据源未开启，而不是显示假数字。

---

## 模型配置（profile）

把一整套启动参数存成名字，起服务时只用一个 `-p`。

```bash
sgl profile create 通用对话-7B --model /models/Qwen2.5-7B-Instruct \
    --set tp-size=4 --set mem-fraction-static=0.85 --set context-length=32768
sgl profile list
sgl profile show 通用对话-7B
sgl serve -p 通用对话-7B --port 30001          # 命令行仍可临时覆盖
sgl serve /models/Qwen2.5-7B-Instruct --set tp-size=8 --dry-run   # 先看计划
```

`--set` 会按参数表做类型转换（`tp-size=4` 存成整数），拼错的参数名会给出最接近的候选。
想**删掉**一条参数（官方高配格导进来的 `--speculative-*` 常有这下场）：表单里选中它，
选「✗ 取消设置」—— 方向键就够，不用记任何命令或暗号。
命令行也留了对等通路（脚本/远程场景）：`sgl profile edit <名> --unset speculative-algorithm`
（想带前导 `--` 写就得 `--unset=--speculative-algorithm`，否则会被当成下一个选项）。
`sgl profile export/import` 用 JSON 在机器之间搬配置。

档位还带一份**环境变量**：官方 MoE 卸载示例里的 `SGLANG_OPT_FP8_WO_A_GEMM=1` 这类
开关决定成败，只抄参数会丢掉它们。`sgl import` 连它一起存，启动时随子进程一起下发。

```bash
sgl profile edit deepseek-offload --env SGLANG_OPT_FP8_WO_A_GEMM=1 --unset-env OLD_FLAG
sgl profile list          # env 列直接告诉你这个档位带几条环境变量
```

`sgl profile edit` 只改你写的那几项：`--set` 不会顺手清掉环境变量，反之也一样。

## 官方配方（import）

官方文档里那条 `sglang serve …` 就是「这个模型该怎么起」的标准答案，所以它是主路径：

```bash
sgl import recipes                        # 先列厂商
sgl import recipes --vendor Qwen          # 再列该厂商的模型 + 特性文档
sgl import recipe Qwen/Qwen3-Next         # 抽成档位（官方命令里的参数一条不差）
sgl import recipe feature/paged-experts   # MoE 专家换页那套 LRU 卸载
sgl import command "SGLANG_OPT_FP8_WO_A_GEMM=1 sglang serve --model-path … --tp-size 8"
sgl import file ./官方文档.md
```

断网也能用：清单来自随包的 `recipes_catalog.json`（38 家厂商 / 138 条配方），
在线看过的文档会缓存到配置目录，之后离线照样导 —— 没缓存过的正文会明确告诉你
是离线导致的，而不是给你一个莫名的 404。

同一份配方**重导是刷新，不是多存一份**。每条导入的档位都带着配方身份
（`sgl profile show` 里的 `recipe` 字段，形如 `Qwen/Qwen3-Next#0`），官方文档改了参数，
再 `sgl import recipe` 一次就就地更新那条档位，不会出现 `official_…_v2`、`_v3` 一排
几乎同名的档位让你猜哪条是新的。手敲/粘贴的命令没有稳定身份，同名时仍另存 `_v2`
（不覆盖你自己建的档位）。

新一代文档（Qwen4 这类 day-0 配方）正文里**一条命令都没有** —— 命令是网页上
Deploy 面板现拼的（`<Deployment config={config} />`，数据在 `src/snippets/configs/…`
的 `cells` 里）。`sgl import` 会跟着那个 import 去取 snippet，把每一格
（硬件 × 精度 × 策略）还原成 `sglang serve …`，然后**按本机 GPU 挑格子**：5090 的机器
只回 5090 那几格，不会甩给你 60 多条 `official_…` 自己挑；本机卡不在官方硬件表里，
就退回官方标了「已验证」的格子，并说清是按什么挑的。同一份权重的几格（只差投机策略）
档位名按策略区分（`…-nvfp4` / `…-nvfp4-dflash2`），配方身份用维度而不是列表下标，
换台机器重导也不会把档位改错。`--host` / `--port` 的占位不写进档位（听
`server.host` / `server.port` 的），填不出真值的占位（`<node0-ip>`、`/path/to/…`）
连同多机格子一起丢掉 —— 宁可不给，也不给你一条必挂的命令。

## 参数推荐（模型 + 硬件 → 参数）

菜单里的快速启动 / 自定义参数 / 新建档位会先读模型的 `config.json`、名字里的
参数量（`32B`、`30B-A3B`、`GPTQ-Int4`）和本机 GPU（卡数、单卡显存），给出
`--tp-size` 与 `--mem-fraction-static` 建议；显存不够会直接说「大概需要 N 张卡」，
而不是默默起一个 OOM 给你看。建议是**建议**：回显命令里看得见，不采纳就一条不加。

模型目录在本机时按**磁盘上的真实体积**估算，不按「参数量 × 每参数字节」猜 ——
FP8 检查点里 embed / lm_head / PLE 这些不量化的部分也是 bf16，名字推算能把 56 GiB
的权重算成 32 GiB，「要几张卡」就差一个量级。MoE 模型显存不够时不会只丢一句
「expect OOM」：主机内存装得下专家就直接给出
`--enable-paged-experts --paged-experts-host-memory-gb N` 这条单卡出路（sglang 的
LRU 专家换页支持块量化 FP8 等常见格式，但和 `--speculative-algorithm` /
`--enable-eplb` 互斥，这句会一并说出来），和 `--ep-size` 一样走**单独确认**。

MoE 模型在 8 卡以上还会多问一句要不要加 `--ep-size` / `--enable-dp-attention`。
这类开关改的是吞吐与路由，不是「能不能起来」，所以**单独确认**，不跟常规建议打包成
一个「是」—— 你没听过的优化不该被一键塞进档位。

## 这台机器上的经验（使用历史）

档位是「你想怎么起」，历史是「这台机器上真起来过什么」。每次启动（成功或失败）都会
记进配置目录的 `usage_history.json`，用途有两个：

- 快速启动时**先问事实再问推算**：这台机器上次就用这组参数起来过（带时间），
  照旧来一遍，还是按卡数重新算一组；
- 空档位启动时，直接把验证过的那组参数带上（以 `--set` 覆盖的形式下发，看得见）；
  档位里本来就写了参数就不插手。
- 档位上次在这台机器上**没起来**的话，启动前先说一句，省得你白等十分钟超时。

同一档位 + 同一模型只保留最近一次成功记录，失败记录不合并 —— 「上次也是这么死的」
和「起来了」一样值钱。

## 参数表（schema）

```bash
sgl schema sync          # 从本机 sglang --help 抓取参数表
sgl schema diff          # 看本机版本与已存参数表差在哪
sgl schema groups        # 按分组概览
sgl schema show tp-size  # 单个参数的说明、类型、默认值（前导 -- 可省）
```

参数表落在配置目录的 JSON 里，随包附带一份默认表，离线也能用。每条参数带
`critical / high / normal / expert` 分层，参数表单先铺常用项，其余收进
「展开更多参数」—— 500 多条参数不该按字母序翻。

表单标题那行小字说的是这张表的来路与新鲜度（`549 条参数 · sglang 1.0.0 ·
来自本机 sglang`）：「这个参数找不到」到底是 sglang 太新、还是本机根本没装，
看一眼标题就知道，不用自己去猜。

官方文档里的**别名写法**（`--model` 等于 `--model-path`、`--ep` 等于 `--ep-size`）
也算认识：同一参数在 `--help` 里常常有几个名字，只认主名就等于自己不认识
`sgl import` 灌进来的官方配置。真敲错了字则给一句能照抄的建议 ——
敲 `--tp` 会告诉你「你是不是想写 `--tp-size`」，而不是原样转达 sglang 的
`unrecognized arguments`。参数表只是提醒，最终认不认还是 sglang 说了算。

## 环境与体检

```bash
sgl system info      # Python、平台、sglang 版本、配置目录
sgl system gpu       # 逐卡利用率 / 显存
sgl system doctor    # 逐项检查并给修复建议（有建议未通过时返回非零）
```

---

## 配置与文件位置

```bash
sgl config path                 # 打印配置目录
sgl config show
sgl config set server.defaults.port 30000
sgl config set server.defaults.host 0.0.0.0
sgl config set ui.dashboard.refresh_ms 500      # 看板刷新间隔（毫秒）
sgl config set ui.dashboard.history_length 900  # 折线保留长度
sgl config unset server.defaults.host
sgl config reset                # 旧文件自动备份为 .yaml.bak
```

| 文件 | 内容 |
| --- | --- |
| `config.yaml` | 服务默认值、`ui.*`（语言 + 看板刷新/历史/窗口开关） |
| `profiles.json` | 模型配置（`builtin_profiles.json` 是自带的内置配置） |
| `sglang_arguments.json` | 从本机 sglang 同步的参数表 |
| `argument_overrides.json` | 你对单个参数的本地修正 |
| `recent_models.json` | 最近用过的模型 |
| `usage_history.json` | 这台机器上「哪组参数真起来过 / 没起来」（见上文使用历史） |
| `recipes_cache.json` | 抓下来的官方配方正文，离线重导靠它 |
| `sgl-cli.log` | 崩溃堆栈与告警（报 bug 时附上它） |

`--config-dir DIR` 可整体换目录，测试与多实例隔离都靠它。

## 给脚本用：JSON 契约

- 机器读只走 **stdout**，人读提示走 stderr，`--json` 时 stdout 是纯净 JSON，可以直接 `| jq`
- 退出码：`0` 成功，非 `0` 失败；错误信息（含 hint）在 stderr

```bash
sgl list --json | jq -r '.servers[] | "\(.port) \(.model)"'
sgl profile show 通用对话-7B --json | jq '.arguments'
sgl dashboard --once 30000          # 渲染一帧就退出，适合 CI 冒烟
```

---

## 开发

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                       # 734 个测试（Python 3.10 上从 sdist 跑同样全绿）
ruff check src tests scripts # 静态检查（`third_party/` 是参考用的上游副本，不在门禁里）
python scripts/smoke_dashboard.py   # 逐个窗口渲染冒烟（含崩溃视图）
python scripts/check_menu_pty.py    # 真 pty 驱一遍主页面 + 主菜单（中英各一轮）
python scripts/audit_locales.py     # 中英文案键与占位符对齐（两边缺 0）
python scripts/audit_placeholders.py --strict  # 每个 t() 调用点传的参填得进文案
python scripts/audit_hardcoded.py   # UI 文案里不许残留中文字面量（当前 0 处）
```

改菜单或加窗口后那三个 audit 脚本与 `check_menu_pty.py` 是真正的门禁：它们专门查
「菜单项 ↔ 分发表 ↔ 语言包」三方失配这种报点离改动点很远的连锁改动。
`audit_placeholders.py` 存在的原因：`t()` 在插值失败时**原样返回模板**（显示层不该
把命令弄崩），于是少传一个参只会把 `{error}` 打上屏、测试全绗。开发时想要当场炸，
导出 `SGL_CLI_STRICT_I18N=1` 再跑。
新增界面文案用 `scripts/add_*_keys.py` 的形状往语言包里补，不要手改 JSON。

发版（版本号、打包、标签、PyPI）见 `RELEASE.md`，历史版本见 `CHANGELOG.md`。

目录结构：

```text
src/sgl_cli/
├── cli/            # argparse 入口、输出层、各子命令（含 menu.py 主菜单）
├── server/         # 进程启停、HTTP 客户端、远程探测、日志文件
├── metrics/        # 快照、历史序列、日志解析、会话表、数据源
├── ui/             # 主页面字标、输入键位、组件、sparkline、导航
│   └── dashboard/  # 看板主循环、采集线程、焦点环、窗口注册表 + panes/
├── config/         # 配置管理器、profile、参数表、同步
├── system/         # GPU 与依赖体检
├── errors/         # 错误类型与下一步提示
└── i18n/           # 中英文案
```

## 许可与反馈

MIT。问题、建议、想加的窗口，提到 **https://github.com/chrisqianz/sgl-cli/issues**，附上 `sgl-cli.log` 和 `sgl system info` 的输出最有用于定位。
