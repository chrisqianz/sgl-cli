# 差距分析：从「参数浏览器」到「参数顾问」

> 项目的唯一目的：**用户不用记命令、不用记参数**。配置怎么起、模型怎么配、
> 参数用哪些，工具应该替用户想到并内置好。
>
> 本文件按这个原则做分层评估，并给出修复顺序。底下所有判断都有代码位置或
> 实测复现，不是印象分。

## 四层模型

| 层 | 用户问题 | 工具应该做到 | 评估时现状 | 现状 |
| --- | --- | --- | --- | --- |
| **L1 入口** | 「我要干的事在哪？」 | 所有主路径都能从菜单点到 | ~65% | ✅ 已补 |
| **L2 参数** | 「这个参数是干嘛的？怎么设？」 | 可浏览、有控件、常用在前、支持环境变量 | ~50% | ✅ 已补 |
| **L3 推荐** | 「我这个模型/机器该用什么参数？」 | 模型 + 硬件 → 直接给出默认值 | ~10% | ✅ 已补 |
| **L4 学习** | 「上次怎么跑成功的？」 | 记住档位、模型、参数，下次一键复用 | ~0% | ✅ 已补 |

评估时的结论是：那是一个**参数浏览器**，不是**参数顾问** —— L1/L2 已经能让人
「不背参数名」，但离「不背参数值、不背组合」有明显距离。

## L1 入口（评估时 ~65%）

评估时的缺口与去处：

1. `import` / `schema` / `model rm` 没有菜单入口（`menu.py` 的 `_MENU_ITEMS` 只有
   9 项，CLI 有 13 个命令组）。官方配方导入是本项目主路径，却要求用户先知道
   `sgl import recipe …`。
   → 主菜单新增「导入官方配方」（厂商 → 模型 → 存档位，另有粘贴命令 / 本地文件）；
   「系统信息」里加「参数表」；「模型管理」里加「删除最近记录」。
2. 档位没有「设置模型」动作，内置档位模型为空时只能去 CLI 改。
   → 档位管理新增「设置 / 更换模型」「编辑环境变量」。
3. `_ask_model` 是自由文本，`sgl model scan` 扫到的模型不出现在选择列表里。
   → `menu._pick_model`：最近用的 + 档位里的 + 扫本机缓存 + 手输，四选一。

## L2 参数（评估时 ~50%）

1. **常用在前失效**：同步后 545 条参数 `priority` 全相同，同组按 flag 字母序排，
   `--aa` 排在 `--tp-size` 前面。
   → `config/ranking.py` 定 `critical/high/normal/expert`；同步层写进表里
   （`sync._merge`），随包表在装载时补出来；`argform._group_flow` 先铺常用项，
   其余收进「展开更多参数」。
2. **`importance` 只存在于 DESIGN**：表单无法先给人看关键项。
   → `ArgumentInfo.importance` + `SchemaManager.get_critical_arguments()`。
3. **环境变量不在链路上**：能存能下发，但 `profile list` 不显示、`profile edit`
   会清空（实测 `SGLANG_OPT_FP8_WO_A_GEMM=1` → `{}`）、表单无法编辑、argv 不回显。
   → `profile list` 多一列 `env`；`edit` 保留并支持 `--env/--unset-env`；
   `argform.browse_environment` 独立一屏；`render_argv` 按 shell 前缀回显。
4. **多值参数编辑坏**：默认显示 Python repr `['a','b']`，改完存成字符串。
   → 列表参数显示 / 接收逗号分隔。
5. **预览与实发不一致**：不回显 env、不含自动注入的 `--enable-metrics`。
   → `render_argv` 增加 `environment` / `enable_metrics` / `use_launch_module`。
6. **拼写拦截误杀合法参数**：`_reject_typoed_serve_flags` 不查参数表，
   `--log-level` 被当成 `--log-file` 的拼写错误（实测确认）。
   → 先问参数表，认识的 flag 一律放行。

## L3 推荐（评估时 ~10%）

1. 8 个内置档位全部 `model_path=""`，`sgl serve -p "通用对话 7B"` →
   `✗ Missing model path`：「内置」只内置了参数，没内置到能启动。
   → 菜单选中时就地选模型并存成同名用户档位（`menu._ensure_profile_model`）；
   CLI 报缺模型时点名档位并给出 `profile edit --model` 那条命令。
2. 没有「模型 → 参数」代码，GPU 探测结果没有任何消费方。
   → `config/recommend.py`：读 `config.json` / 名字里的 `32B`、`30B-A3B`、
   `GPTQ-Int4` + 探测卡数与单卡显存 → 给 `--tp-size`、`--mem-fraction-static`；
   显存不够直接说「大概需要 N 张卡」。快速启动 / 自定义参数 / 新建档位都能一键采纳，
   不采纳就一条不加。
3. 快速启动传空 `arguments`，不沿用任何推荐。
   → 先给建议参数，回显 argv 后再启动。

## L4 学习（评估时 ~0%）

1. `ProfileStore.mark_used()` 与 `add_recent_model()` **从未被调用**，
   `use_count` 永远是 0、`recent_models.json` 永远不存在。
   → `server_cmds._record_usage()` 在启动成功后写这两处（失败只记日志，不影响服务）。
2. 档位列表不按最近使用排。
   → 内置档位（模板）固定在前，用户档位按 `last_used_at` 倒序。
3. 模型选择器看不到「上次用的」。
   → `_recent_model()` / `_model_candidates()` 优先最近成功启动的模型。

---

## 附：上一轮确认的具体缺陷（本轮一并处理）

| 缺陷 | 去处 |
| --- | --- |
| `save()` 把合并后的默认值写回，关闭后续自动发现 | `ConfigManager.save` 只写 `_authored`；另修 `authored()` 未先 `load()`（新实例上永远读到「没配过」，会把用户显式配的 binary 盖掉） |
| `_reject_typoed_serve_flags` 误杀 `--log-level` | 先查参数表 |
| `serve` 的模型位置参数在 `--` 透传场景误解析 | 模型解析统一在合并参数之后 |
| `--set model_path=` 静默失效 | 先取出参与模型选择再清理（位置参数 > `--set` > 档位） |
| `argform` 的 `exclude` 无人使用 | 档位改参数时排除 `--model-path`（模型有专门入口） |
| `_manual_flow` 用 `SystemExit` 退出，连带退出整个菜单 | 捕获 `(Exception, SystemExit)`，说人话后回到表单 |
| `vendor/<name>` 配方 id 不可解析（拼成一个 404 路径） | 明确报「这是厂商不是配方」，并给出 `--vendor` 那条命令 |

## 本轮补的收尾（评估之后追加）

| 缺陷 | 去处 |
| --- | --- |
| 同一份官方配方重导一次就多一排 `official_…_v2…_v12`（真机证据：Qwen3-Next 那份文档跑到 `_v12`） | `Profile.recipe` 存配方身份（`Qwen/Qwen3-Next#0`），`_persist` 命中同一身份就沿用原名**就地更新**；无身份的粘贴命令仍走 `_v2`，不覆盖用户的东西 |
| `sgl profile list` 长档位名把整张表撑爆（name 列 `no_wrap`，其余列被挤成一列一个字母） | `_clip()` 按显示宽度截断 name/model；`table()` 的标题改成 `Text(no_wrap, overflow="ellipsis")`，长标题不再按字符折行 |
| 官方写法 `--model` / `--ep` 被判成未知参数；用户敲 `--tp` 只得到一句「不认识」 | `SchemaManager` 装载期建别名索引（`--ep` → `--ep-size`，来自 `--help` 同一条目的多个写法）；新增 `resolve_flag()` / `suggest_flag()`，警告与 `UnknownArgumentError` 都带上「did you mean」 |
| MoE 的 `--ep-size` / `--enable-dp-attention` 只写在备注里，用户想采纳只能手敲 | `Recommendation.optional` 单独一档，确认屏上**单独问一次**；不点就不加 |
| 没有「这台机器上哪组参数真跑成功过」这件事 | `usage_history.json` + `record_run` / `last_successful_run`；快速启动先问验证过的那组参数，再退到推算；空档位启动时以 `--set` 覆盖的形式沿用；启动失败也记一笔，档位启动前先提示「上次这个档位在这台机器上没起来」 |
| `third_party/README.md` 指向不存在的 `docs/superpowers/plans/…`、`ADR 132`、`tools/port_from_vllm.py` | 改成指向真存在的 `DESIGN.md`、随包参数表与 `scripts/audit_*.py`；`DESIGN.md` 的 §6.1 落盘布局 / §6.4 Profile 模型 / §7 命令表同步到实现现状 |

## 本轮补的收尾（渲染层，来自真机截图）

| 缺陷 | 去处 |
| --- | --- |
| 参数分组屏把样式标签原样打在屏幕上（真机：`编辑参数 · test  [dim]548 条参数 · sglang 1.0.0 · 来自本机 sglang[/dim]:`、`模型  [dim]0/44[/dim]`）。`inquirer` 用 `readchar` + `print` 自己画列表，**不经过 rich**，markup 对它只是普通字符 | `ui/navigation.py` 加 `_plain()`（剥标签）与 `_display_map()`（剥完还能映射回**原标签**，上层到处在用 `labels.index(picked)` 反解下标）；`unified_prompt` / `prompt_choice` 交给 inquirer 的一律是纯文本，返回值仍是调用方传进来的那个串 |
| 拿 `Text.from_markup` 一把梭会把内容吃掉：`pip install 'sglang[all]'` 变成 `pip install sglang`、`--json-args {"a": 1}` 少一截 | 只按白名单剥我们自己那批样式标签；刻意**不收** `b` / `i` / `u` 单字母别名（可见文本里出现 `[i]` 的概率不为零） |
| 参数表的 `source` / `sglang_version` / `generated_at` 属性不触发装载，谁先读谁拿到默认的「bundled / ?」—— 而表头 `_table_note` 正好先读版本号，同步过的表会被报成「? · 随包精简表」，跟同一屏下面的全量分组计数自相矛盾 | 三个属性自己先 `_ensure_loaded()`；表头与「这张表可不可信」的判断不再取决于读取顺序 |
| pty 检查只覆盖主菜单，参数表单这一屏**从来没人端到端看过**，所以标签泄漏一路活到真机 | `scripts/check_menu_pty.py` 加参数表单屏（往假 HOME 塞一张合成「已同步」表，中英各 3 项断言：无标签泄漏 / 表头三项信息 / 分组计数）；顺带让 `run_menu` 支持 `argv`，子进程已退出时发键不再把检查挂在 `EIO` 上 |
| pytest 里 `unified_prompt` 被 `Script` 整个换掉，「表单里带样式 → 交给 inquirer 前剥掉 → 返回原标签」这条链没有任何一层看过 | `test_argform.py` 加「真 `unified_prompt` + 假 inquirer」的分组导航用例；`test_ui_prompt_markup.py` 补 inquirer 侧 7 项（含 `sglang[all]`、`{"a": 1}`、未闭合方括号） |

## 本轮补的收尾（Deploy 面板式官方文档）

真机触发：`sgl import Qwen/Qwen4-35B-A3B` → 「在 docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx 里没找到 sglang 启动命令」。查证：那份文档正文里**确实一条命令都没有**（`launch_server` 0 处、`sglang serve` 只出现在两句散文里），参数在
`import { config } from "/src/snippets/configs/Qwen/qwen4.jsx"` 的 `cells` 数组（66 格）里，
由 `_deployment.jsx` 现场拼给用户看。老抽取器只认 ```` ``` ```` 块里的 `launch_server` /
`sglang serve`，于是**核心路径整条断掉**。

| 缺陷 | 去处 |
| --- | --- |
| 面板式文档导入必失败，且错误信息没告诉用户命令到底在哪 | `RecipesFetcher.fetch()` 正文抽不到命令时跟着 `import { config }` 去取 snippet（`docs/<path>` → `<path>` → `docs/cookbook/<path>` 逐个试）；仍取不到才报错，并且说得出「命令在 `…/qwen4.jsx` 的 cells 里」 |
| 官方一份表 60+ 格，全导等于把「不用记参数」换成「在一排 `official_…` 里自己挑」 | `select_cells()`：先按本机 GPU 名对格子（`detect_gpu_names()`，`rtx5090` ↔ `NVIDIA GeForce RTX 5090 D`），对不上退回官方验证过的并按（精度 × 策略）去重，都不行才照原样给；提示里说清按什么挑的 |
| 同一份权重的几格（只差投机策略）档位名相同 → 一批存下去后一条**静默盖掉**前一条 | `distinguish_names()` 按策略加后缀；`_persist` 补上 `taken.append(name)`（原来只在开头取一次名字快照，同批重名不设防） |
| `{{MODEL_NAME}}` / `{{HOST_IP}}` / `<node0-ip>` 这些占位原样进档位 = 一条必挂的命令 | 按 `modelNames`（`variant|quant` → 仓库 id）与 `placeholders.default` 填值；`--host`/`--port` 直接丢掉（听 `server.host`/`server.port`）；默认值是 `<…>` / `/path/to/…` / 仍是 `{{…}}` / 含 `${}` 的 flag 连同 `nnodes > 1` 的多机格子一起丢弃 |
| JS 字面量不好切：注释里的 `don't` 被当字符串开头吞掉一整段、`--json-args {"a": 1}` 里的 `{` 让括号数错、`{\"a\": 1}` 的转义原样留下、单引号 flag 整个不见、`modelNames` 的带引号 key（含 `\|`）一个都抓不到 | 自己写的 brace/quote 配对解析：`_without_comments()` 先剥注释、`_literal()` 跳过引号内容配对括号、`_strings()` 吃三种引号并还原转义、`_js_map()` 同时吃 `"key": "v"` 与 `key: "v"`；带空格的值用 `shlex.quote` 包起来，否则 `shlex` 把值劈成两半、后半截变位置参数 |
| 档位里的 `--tp`（官方简写）与 `recipe` 身份 | `--tp` 走已登记的别名索引（`unknown=-` 实测无告警）；配方身份用维度（`#hw=…|quant=…|strategy=…`）而不是下标 —— 换台机器匹配到的格子不同，下标会改错档位 |

## 本轮补的收尾（推荐认识 CPU 换页）

真机触发：用户导入 Qwen4-35B-A3B-FP8（5090 D 单卡），推荐说「weights need about
2 GPUs … expect OOM or enable offload/quantization」，用户反问「sglang 不是支持 LRU
把 MoE 换页到 CPU 吗，怎么不支持 FP8」。查证：`paged_experts/formats.py` 的
`Fp8BlockFormat` 明确支持块量化 FP8（用户权重 `weight_block_size: [128,128]` 正中），
`method.py:497` 还查出换页与投机解码互斥 —— 推荐那句废话两头都误导了人。

| 缺陷 | 去处 |
| --- | --- |
| 体积按「参数量 × 每参数字节」猜：FP8 的 embed/lm_head/PLE 都是 bf16，56 GiB 被算成 32 GiB，「几张卡」直接错 | `ModelFacts.weights_gib`：目录在本地时按权重文件真实字节数算（`_weights_bytes`，含 pt/pth），名字推算退为兜底 |
| MoE 显存不够只会说 "expect OOM or enable offload/quantization"，等于没说 | `_short_of_vram_note()`：主机内存装得下专家时给出 `--enable-paged-experts --paged-experts-host-memory-gb N`（N = min(主机−8, 权重体积)）并进 `optional` 单独确认；说清与 `--speculative-algorithm` / `--enable-eplb` 互斥 |
| 主机内存装不下专家时给出必挂的可选项 | `detect_host_memory_gib()`（psutil → /proc/meminfo → None）；`host < 权重 × 0.9` 时退回 OOM 话术，不给可选项 |

## 本轮补的收尾（档位里的参数删得掉）

真机触发：用户要按上一条的建议删掉 FP8 档位里的 4 条 `--speculative-*`，在参数
表单里找不到任何删除入口。查证：布尔/choice 有「不设置」选项，**int/文本没有** ——
代码注释写着「空行 = 取消设置」，但 `prompt_text` 空输入会原样回填默认值
（`common.py:143`），空行永远换不来空：已设上的数字参数在表单里**根本删不掉**。

| 缺陷 | 去处 |
| --- | --- |
| int/文本参数没有清空入口，且隐藏手势（空行）在已有值时不可达 | 第一轮用 `-` 哨兵 + 提示行，被用户打回：「记一个 `-`」还是在让用户记东西，**删除必须是方向键选得到的选项**。最终形态：自由输入框前加一屏动作菜单 `_value_action`（已设值时给「✏ 改值 / ✗ 取消设置」，新 key `argform.value_actions`/`change_value`/`unset_action`），`-` 降级为老手快捷通路；未设值的参数不进菜单，改值路径只多一次回车 |
| 命令行没有对等通路（只有 `--set`/`--env`/`--unset-env`，删参数只能 `--set x=null` 留一条 null 垃圾） | `sgl profile edit --unset FLAG` 作为**脚本/远程场景**的对等通路保留（append，`normalize_flag` 归一，删不存在的键是 no-op）；带前导 `--` 须 `--unset=--flag`（argparse 语义，测试钉死并写进 README）。主路径仍是菜单，README 也按这个顺序写 |
| 「空行=清空」这个假设本身没有测试守着 | `test_prompt_text_empty_input_echoes_default` 钉死 `prompt_text` 的默认值回填行为；配套 9 条清空回归（选项可选性、改值进输入框、菜单返回=不改、未设值不进菜单、负数 `-5` 不被误当清空） |

## 本轮补的收尾（★ 不掉的两层根因 + 开关不是开关）

真机追问：「用 - 取消了，五角星★还在」。查证是两层叠加：

| 层 | 根因 | 去处 |
| --- | --- | --- |
| 进程 | 用户菜单进程 13:54 启动，新代码 14:26 才同步 —— 跑的仍是旧内存镜像（editable 安装也救不了已启动的进程） | 结论级：重启菜单即新代码；表单内删除逻辑用 9 选项版回归 + pty 复现钉死（取消设置一落，下一屏 ★ 即消失） |
| 保存 | `confirm()` 空回车 = **否**：「把这些参数存进档位？(y/N)」按回车 = 默默丢弃全部改动，重开 ★ 全在 —— 用户投诉的直接成因 | `confirm` 加 `default` 参数（空回车跟默认，显示 `[Y/n]`）；编辑档位保存确认改为默认「存」；保存前回显「本次改动：删 --speculative-algorithm、…」**点名**；没改任何东西不再问保存 |
| 类型 | `_TYPE_RE` 把说明里第一个 `(...)` 当类型：`(K)`→`k`、`(GiB)`→`gib`、`(dontneed)`→…共 21 种乱码类型；`--enable-paged-experts` 等 **60 多条 store_true 全退化成文本框**——要"勾选"的开关勾不了 | 类型只认白名单（str/int/float/bool/choice），容量时间单位→数字（gib/ms/…→float），`--enable-*/--disable-*/--no-*` 且无可信 metavar → bool；服务器重同步后 bool 108→148、乱码归零，真 pty 验证「启用/关闭/不设置」三态可见 |

新增回归：sync 类型 6 条（`(K)` 不当类型、`(GiB)`→数字、choice 优先、enable/no 前缀）；菜单保存 4 条（回车=存、点名删除、拒存不动旧值、无改动不问）；confirm 空回车语义 2 条。

## 本轮补的收尾（启动失败要说真话）

真机现场：Qwen4 FP8 权重（`transformers_version 5.26.0.dev0`，model_type `qwen4_moe`）在 sglang 1.0.0 上起不来 —— sglang 1.0.0 锁 `transformers==5.19.0`，且源码里没有 `Qwen4Moe`；transformers 那句「升级 transformers」是标准误导话术。我们侧的账：

| 缺陷 | 去处 |
| --- | --- |
| 进程崩溃后打印 `exited before becoming ready (exit=None)`（`_exit_code` 只在 `_finalize` 落账） | `ServerProcess.exit_code` 属性改为 `poll()` 现取；manager 话术分支：活着=「did not become ready within Ns (still running)」 |
| 启动失败只回显日志，用户被误导话术牵着走 | `manager` 加最小归因表 `_FAILURE_ATTRIBUTIONS`：`does not recognize this architecture` → 指路官方 cookbook 升 sglang、**别**单升 transformers；`out of memory` → 指路 mem-fraction/换页 |
| 「可选项不影响能不能起来」把话说满（本版恰是起不来） | `apply_optional` 文案改为「主要影响吞吐/路由；启动失败时去掉它们再试一次」 |

cookbook 实查（`docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`）：Qwen4 要求按官方安装指南装 sglang（源码 `pip install -e "python"` 或 `lmsysorg/sglang:qwen4` 镜像），venv 里的 sglang 1.0.0 不支持这批权重。

## 本轮补的收尾（sglang 一升级，参数表要跟上去）

真机场景：Qwen4 支持在 PR #55182（未合并），按官方路径把 PR 源码装进服务器 venv 后，
我们的参数表还记着 sglang 1.0.0 —— 新参数不在表里、删掉的参数还勾得到，「sglang
一更新就能跑」就断在这。顺带把真机验证做成脚本（ssh 一行流套 python 会被 bash 的
括号抢走：`syntax error near unexpected token '('`）。

| 缺陷 | 去处 |
| --- | --- |
| `_ensure_full_table` 只管「随包精简表 → 全量表」，sglang 升级后旧表永不重拉 | 加 `_table_is_stale()`：表记的 `sglang_version` 与本机探测（`sync._probe_version`）对不上就自动重同步；任何一头拿不到版本就不动（旧表好过没有表，更不能陷入反复同步）；3 条回归（漂移重拉 / 同版本不白跑 `--help` / 探不到不动） |
| 真机端到端验证靠 ssh 手敲一行流，引号一碰就炸 | `scripts/verify_qwen4_serve.py`：走 sgl-cli 自己的启动链路（档位 → `manager.start` → `/health` → `POST /generate` 冒烟 → 收尾），失败自动打 `error_tail` + 日志路径；`--keep` 留服务给人接棒，`--set key=value` 临时覆盖参数不动档位；一条龙（腾卡/验证/恢复推理服务）写进 `VERIFY_QWEN4.md` |
| co-tenant 占卡把 sglang 打成 CUDA OOM，watchdog 杀树后我们只报 `exited (exit=-9)`，把被杀说成体面退出 | `_start_failure_message` 加信号分支（`killed by signal N` + 指路看日志上文：watchdog 杀树或内核出手）；`out of memory` 归因升级：先让人看 `nvidia-smi` 有没有人占着卡（torch 日志本就点名 PID）——本轮真机死因恰是 FreeToken 占着 30 GiB 显存 |
| 用户问「必须要 admin-key 吗」，没人给过准话 | 查证 sglang 1.0.0 鉴权源码（`srt/utils/auth.py` + `auth_levels.json`）：`/health*`、`/metrics` **配不配 key 都放行**；admin key 只管 ADMIN_FORCE 的管理面路由（权重冻结/动态日志），sgl-cli 从不调它们 —— 不用在意。要留意的只有：与 `--grpc-port` 互斥、`SGLANG_ADMIN_API_KEY` 环境变量也算「配了」 |

服务器侧查证（PR 安装路径，供复现）：venv 是 uv 建的、**里面没有 pip**，用
`uv pip install -p <venv>/bin/python`；浅克隆 `--depth 1` + `git fetch --depth 1 origin
refs/pull/55182/head`（blob:none 全量历史会被 GitHub 掐线）；`--no-build-isolation
--no-deps` + `SETUPTOOLS_SCM_PRETEND_VERSION`（pyproject 的 build-requires 会重拉
torch；Rust 扩展在无 `setuptools_rust` 时自动跳过，运行期纯 Python 回退）；依赖 pin
与已装完全一致（`sglang-kernel==0.4.11`、`transformers==5.19.0`）。装后
`sgl schema sync`：561 条 · +16 −0 ~15 · bool 155，档位 flags 全部认识。

真机冒烟**已通**（2026-12-11 16:27）：`PASS: 启动 / health / 生成 全通`，
`/generate` 回了 15 tokens 的真话。中途两次真机死亡各有真因：① FreeToken 占卡
→ CUDA OOM（归因话术抓到了）；② PR 的 `store.py` 漏 `hasattr(os, "memfd_create")`
守卫，Python 3.12 上 AttributeError（`scripts/patch_sglang_memfd.py` 本地补齐，
上游修复后删）。腾卡一条龙命令留在 `VERIFY_QWEN4.md`。

## 本轮补的收尾（看板崩在告警窗口）

真机现场：实时看板 `dashboard render failed: NotRenderableError: Unable to get
render width for (<text '告警 ✓'…>, <text '✓ 无告警：运行 0\n'…>)`。查证：所有窗口
的返回值被 `app.py` 直接塞进 `Panel`，唯独 `render_alerts` 返回了裸元组
`(标题, 正文)` —— rich 到 measure 阶段才炸，而**没有任何一条测试把窗口真渲染过**。

| 缺陷 | 去处 |
| --- | --- |
| `render_alerts` 返回裸元组，Panel 测量即崩 | 按同目录 `load`/`perf` 的既有约定走 `_stack(...)`（Group）返回单个 renderable |
| 窗口返回值是不是合法 renderable，没有一层测试看过 | `tests/test_dashboard_panes.py`：注册表里**每个**窗口 × 「已停止/运行中」两种上下文，都过一遍真实崩溃点（`Panel(result)` + `Measurement.get`；元组在构造期不报错、测量期才炸，所以必须测到 measure）；配套验证「元组确实会在 measure 阶段抛 NotRenderableError」，保证测试不是摆设 |

## 本轮补的收尾（看板排面 + 启动后直达看板）

真机反馈：「各小窗口布局很不协调，都不在一个面」+「模型启动完成后的菜单应该增加
直接到实时看板的入口」。

| 缺陷 | 去处 |
| --- | --- |
| 每行高度全凭内容顶：pane 拿到的 ``ctx.height`` 是**整屏高**，logs 按整屏铺、alerts 三行，同排互相顶歪，整屏还可能超高刷滚动 | ``_row_heights`` 按各行 ``min_height`` 分配可用行数（保底 3、余数给需求最大的行）；``Panel(height=row_h)`` 强制等高（多余裁掉）；``ctx`` 拿到的是**自己格子**的宽高（logs/告警按真实预算出内容，横向不在半词处被边框劈开）；4 条回归：分配守恒 / 矮终端保底 / 空布局 / 同排等高 + 整屏行数 ≤ 终端 |
| 启动完成回到主菜单，看板入口要用户自己找 —— 而刚等完启动正是最想看到它的一刻 | ``_serve_and_offer_dashboard``：三条启动路径（快速/档位/自定义）统一收口，``manager.running`` 为真才问「▶ 打开实时看板 / 返回菜单」（方向键选得到，失败与探测异常不问）；3 条回归 |

| 告警独占一行（`DEFAULT_CELLS` 里 `(0,0,8)`），一整排只放一个窗口 | 告警并入第二排与 kv/gpu/scheduler 并排（`(0,2,3)`），腾出的行让指标区更高；回归钉「告警不许独占一行」。**注意**：看板退出会把格子坐标写回 `config.yaml`；后续已改成「只写偏离默认的项」，见下一节 |
| 并发/延迟/吞吐/GPU 窗口的标签列用 `f"{label:<12}"` 补齐 —— 数的是**字符**，CJK 一字两格，中英混排行里进度条/数值各排各的队（真机点名「条不对齐」） | `sparkline.py` 加 `display_cells`（wcwidth，rich 自带依赖）与 `pad_cells`；`gauge_row` 与 perf 四处标签列全部改按显示宽度补齐；4 条回归：gauge_row 各方言标签同列、并发四条 CJK 标签条同列起笔、延迟 avg 同列、（布局侧）行高契约 |

| 看板每帧 `console.clear()` 再重画 —— 整屏擦除让终端每秒白闪一次（真机：「屏幕不断的闪」） | `_redraw`：先 `capture` 成串，再「光标归位 → 覆写 → 按上一帧行数补擦尾行（`\033[J`）」，只有第一帧才配一次真清屏；交互会话期间藏光标（覆写里光标乱跳是另一种闪）；非 TTY 直出不污染管道。回归钉死：第二帧不得出现 `\033[2J`，且必须出现归位与补擦 |
| 进度条本身还欠两口气：右值数字位数不同各排各的队；宽终端里条固定 12 格浪费 | `gauge_row` 加 `right_width`（显示宽度右对齐）；并发/GPU 显存的条宽改 `max(8, min(24, ctx.width - 20))` 跟格子走；回归：右值同列收尾 + 宽窄终端条宽对比 |

## 本轮补的收尾（看板第二轮：整屏快照驱动的排面修正）

截图读不到，就自己造一帧：`scripts/snapshot_dashboard.py` 用真实 dataclass 拼一份
「运行中 / 空态」的整屏文本快照（`--width/--height/--empty`），不连服务、不碰真机。
这一轮的问题全是快照里肉眼可见的，不再靠口头描述。

| 缺陷 | 去处 |
| --- | --- |
| 默认布局一排四个窗口：`plan_layout` 按最小宽度裁掉权重最轻的 —— **GPU 窗口整块消失** | 默认回到 3×3（每排三个），120 列上 `hidden == []`；回归钉「120 列不许少窗口」+「告警不许独占一行」。**第三轮又改为四排、日志独占整排，见下节** |
| 退出看板把所有格子坐标写回 `ui.dashboard.panes` —— 之后默认布局怎么改都被旧坐标压住（「告警还是独占一行」复发真因） | `to_prefs` 只写**偏离默认**的项（`cell` 与 `DEFAULT_CELLS` 不同 / `enabled` 非默认才写）；回归：默认布局退出后配置里不留 `panes` |
| 状态栏漏出 `{seconds} 秒前更新` 占位符；焦点标题拼错键名，整行折出裸 key `pane.session.title`；模型全路径把状态栏顶过屏宽 | 语言包占位符改 `{age}`；焦点标题走 `registry.get(id).title()`；模型只留 basename；状态栏按剩余宽度裁模型名 + `Text.truncate` 兜底，80 列也不折行；回归：无占位符/裸 key、各宽度不超屏 |
| 一排窗口交给 `Table` 按 ratio 分配：它会先满足「内容想要多宽」——空态告警长句把整排顶出屏幕（延迟面板右半边被切掉）；告警又常被挤到 18 列 | 列宽自己算、显式 `add_column(width=)`：`内容宽 = 总宽 − 间隙 − 每列边框/内边距`；pane 的 `ctx.width` 与实际格子一致 |
| GPU 窗口一行塞「名字 / 利用率条 / 显存 / 温度 / 功耗」必折行，折行后同排下一张卡位置就飘 | 名字先让位给利用率条；显存/功耗放不下自动换第二行（按宽度取舍，绝不折行）；显存条与并发条宽按 `ctx.width - 19` 收紧 |
| 延迟窗口 `p50/p95/p99` 和 avg 挤一行，40 列格子里折成两行（真机最扎眼的一处） | `avg` 一行 + 分位数单独一行；单位过秒自动换 `4.31s`，窄格子按 p50→p95→p99 截尾；回归：每一行都不超过格子宽度 |
| 会话窗口 6 列表头在 40 列里折行（「会话 ID」→「会话」/「ID」），数据行跟着折 | `mini_table` 改 `no_wrap + ellipsis`；会话表合并为 4 列（状态灯并入阶段、tok 紧凑单位 `82.4k`、丢弃恒为推断的 src 列）；回归由 `test_panes.py` 会话用例覆盖 |

## 本轮补的收尾（看板第三轮：tok 空 + 日志太窄）

真机反馈：「会话里的 decode tok 没有数据」+「日志太小看不到信息，窗口排不下可以
优化掉价值不高的窗口」。前者不是布局问题，是**日志格式对不上**；后者把日志从
一格里的一小块提升为独占整排（列宽比行高更致命：截断发生在 40 列左右）。

| 缺陷 | 去处 |
| --- | --- |
| 会话窗口 tok 列永远「—」：真实 sglang 的 decode 行是 `#full token: 67328`（整批 KV token），解析器只映射 `#token`，`tokens_est` 永远拿不到值 | `log_parser` 映射 `full_token → batch_tokens`（旧 `#token` 保留兜底）；`SessionTracker` 按 `#running-req` 把整批总量平均到每个活跃行，并统一刷新相位/last_seen（以前只贴最老一行）；回归喂真机原样日志行 |
| 日志兜底的吞吐一直是空：`gen throughput (token/s): 78.93` 的键名后、冒号前带括号单位，`_KV_RE` 整对跳过 | 正则允许键后可选 `(单位)` 再吃冒号；真机 decode/prefill 两行回归钉 `generation_throughput` / `prompt_throughput` / `new_tokens` |
| 日志窗口只有 1/3 屏宽（约 39 列）：时间戳+级别+正文被 `…` 截断，排障时最想看的那半句最常丢 | 默认布局改四排：指标 3+3、运维 2（告警+延迟）、**日志独占最后一排**（116 列、按需求分到最高一格）；120 列 `hidden == []`，回归钉「日志独占整排」 |
| 四排后矮格子里的 GPU 曲线会把功耗行挤出边框 | GPU 窗口 `ctx.height < 10` 时先让位 sparkline，数字全部保住 |
| 延迟窗口在宽格子里仍两行一指标，八行格子放不下第三项 | 分位数能塞进 avg 同一行时就内联（宽格子省 3 行），塞不下才换行/截尾；窄格子行为不变 |

## 本轮补的收尾（启动卡在 startup_complete：★ 根因是继承来的代理）

真机（Qwen4 档位）：进度报到 `startup_complete` 之后就没声了，界面一路刷
`/health 未通过（首次生成很慢？）`，最后服务在 **8 分钟后自己消失**。

**根因：`http_proxy` / `https_proxy` / `all_proxy` 被继承进了 sglang。**
这台机器为了拉 GitHub 在终端里导出了代理，菜单进程继承了它；sglang 起完 HTTP 后
**自己用 `requests` 回打 `127.0.0.1:<port>/model_info` 做 warmup**，而 `requests`
不会为 localhost 自动绕过代理，于是这次回打被送到外网代理拿到 `502`：重试 120 次
（约 8 分钟）后 `Initialization failed. warmup error` → `kill_process_tree` 自杀。
这期间 `server_status` 永远停在 `Starting`，`/ready` 与 `/health` 永远 503 ——
但 `POST /generate` 其实一直 200（现场实测 0.15s）。我们自己的 httpx 探测同样走了
代理，`ready()` 拿到的是 `None`（不是 `False`），既不算就绪也不触发宽限，界面就
一直挂着「/health 未通过」。

现场证据：

```
/proc/<sglang>/environ → http_proxy=https_proxy=all_proxy=http://…:7890
带代理 requests 打 127.0.0.1 → 502 (3s)；httpx → ReadTimeout
curl --noproxy '*'     → /ready 200，POST /generate 200 (0.18s)
修前日志：Initialization failed. warmup error …    （8 分钟后自杀）
修后日志：The server is fired up and ready to roll! （/ready 随即 200）
```

| 缺陷 | 去处 |
| --- | --- |
| 子进程整份继承父进程环境，代理变量原样带进 sglang，warmup 回打本机被代理截走 | `_child_env` 永远下发 env，并把 `no_proxy` / `NO_PROXY` 合并进 `127.0.0.1,localhost,::1`（原有条目保留；`http_proxy` 本身不动，拉模型还要用） |
| 我们自己的探测走代理：本机端点被送到外网代理，`ready()` 回 `None`、`health()` 回 `False` | `ServerClient` 的所有 httpx 调用一律 `trust_env=False` |
| 就绪只认 `/health`，而这个版本 `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION` 默认 True（真跑一次 1 token 生成，最快 1 秒才回） | `ready()` 走 `/ready`（不跑生成）当闸门，`/health` 只作确认；`/ready` 说没就绪时不去打 `/health`；404（老版本）→ `None` 退回 `/health` |
| `health()` 超时 `min(1.5, timeout)` 偏紧 | `HEALTH_TIMEOUT = 12`、`READY_TIMEOUT = 2`；周期性状态探测一律走 `/ready` |
| 只报日志里程碑，里程碑不动就一直不出声 | 无新里程碑时每 `PROGRESS_INTERVAL=5s` 报「在等什么（已等 Ns）」；`/ready` 通了但 `/health` 持续不过 → `HEALTH_GRACE_SECONDS=30s` 后收口成「已启动 + 提醒」 |
| 看板每秒调 `healthy()` = 每秒往引擎塞一次生成 | `ServerHandle.healthy()` / `RemoteServer.healthy()` / `sgl status` 的 `_probe` 改为 `/ready` 优先（老版本才退回短超时 `/health`） |
| `--host 0.0.0.0` 被当探测地址（绑 `::` 时压根连不上） | `ServerManager.client()` 把通配地址归一成 `127.0.0.1` |

回归：`_child_env` 必须注入回环 `no_proxy`（空档位也要下发、原有条目保留）、
`ServerClient` 在 `http_proxy` 指向黑洞时仍能探通本机、`/ready` 不过时不打
`/health`、health 预算 ≥5s、慢几轮后才通也算就绪、宽限收口带提醒、老版本退回、
进度不许沉默、进程死了不算就绪、404→None、通配地址归一，外加真 HTTP stub 的
两条端到端（`/health` 每次 2.5s 仍判成功；`/health` 永远超预算时在宽限内收口）。

**排查口诀**：服务日志已经 `startup complete`、菜单却说没就绪时，先
`curl --noproxy '*' http://127.0.0.1:<port>/ready` 和 `POST /generate` 各打一次；
两者不一致就是代理或状态机问题，别再怀疑「启动慢」。

## 还欠的（下次）

- 交互列表一屏只画 13 项（inquirer 的 `MAX_OPTIONS_DISPLAYED_AT_ONCE`）。参数分组屏
  12 组时首屏看不到「高级（其它）/ 改好了 / 返回」，得按 ↓ 才知道还有东西 —— 下一步
  要么把窗口放大到终端高度，要么把分组改成分页。
- 推荐仍只**自动**给 `--tp-size` / `--mem-fraction-static`，`--ep-size` 那一档要用户点头。
  下一步是记住「这个模型上用户采纳过哪一档」，同一个模型第二次不用再问。
- 失败历史只说得出「没起来」，还没把日志里那行 `CUDA out of memory` /
  `insufficient memory` 摘出来当原因 —— 那才是真正省时间的半句。
- `usage_history.json` 按 (档位, 模型) 只留最近一次成功 + 全部失败，总量封顶 60 条；
  配置目录放进 dotfiles / NFS 时历史会跟着机器跑，可能需要按 hostname 分组。
- Deploy 面板只还原了 **python 模式**（`sglang serve` + 前置 env）。同一格官方还有
  docker 模式（`docker run --gpus all …`）、把 `flags` / `env` 写成 `(s) => …` 函数的
  格子、以及多机格子（要人肉填 head 节点 IP）—— 现在一律跳过。真要用时得先决定是
  「问用户要那几个值」还是「直说这类格子导不了」，别偷偷给一条起不来的命令。
- 挑格子只看 GPU 名，没看**卡数**：官方那格是 `--tp 1` 的单卡配方，8 卡机器上用户
  多半想要多卡那一格；`detect_gpus()` 已经有卡数与单卡显存，可以参与匹配与提示。
- 采纳换页建议时**不代删**档位里已有的 `--speculative-algorithm`：note 会预先说清
  互斥，但用户点了「采纳」又留着投机开关的话，还是要等 sglang 启动时报错才发现。
  要么采纳时联动去掉冲突项并回显，要么在确认屏上就把它列成「会一并移除」。
