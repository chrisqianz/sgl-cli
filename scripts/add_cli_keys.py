"""一次性补齐 CLI/看板用到的文案键（zh + en）。"""

import json
from pathlib import Path

LOCALES = Path("src/sgl_cli/i18n/locales")

K: dict[str, tuple[str, str]] = {
    # ---------------------------------------------------------------- 顶层说明
    "cli.description": (
        "SGLang 推理服务的终端控制台",
        "Terminal console for SGLang inference servers",
    ),
    "cli.epilog": (
        "示例：\n"
        "  sgl                              进入交互菜单\n"
        "  sgl serve -p 通用对话 7B          用配置启动服务\n"
        "  sgl serve /models/Qwen2.5-7B --set mem-fraction-static=0.85\n"
        "  sgl dashboard                    打开多窗口监控看板\n"
        "  sgl logs --follow --level warning\n"
        "  sgl system doctor                环境体检与修复建议\n\n"
        "反馈：https://github.com/chrisqianz/sgl-cli/issues",
        "Examples:\n"
        "  sgl                              open the interactive menu\n"
        "  sgl serve -p chat-7b             start a server from a profile\n"
        "  sgl serve /models/Qwen2.5-7B --set mem-fraction-static=0.85\n"
        "  sgl dashboard                    open the multi-pane dashboard\n"
        "  sgl logs --follow --level warning\n"
        "  sgl system doctor                check environment and fixes\n\n"
        "Feedback: https://github.com/chrisqianz/sgl-cli/issues",
    ),
    "cli.interrupted": ("已取消", "Interrupted"),
    "cli.unexpected_error": ("出现未预期的错误：{error}", "Unexpected error: {error}"),
    "cli.unexpected_hint": (
        "完整堆栈已写入配置目录下的 sgl-cli.log，附上它提到 https://github.com/chrisqianz/sgl-cli/issues",
        "The full traceback is in sgl-cli.log inside your config dir — open an issue at https://github.com/chrisqianz/sgl-cli/issues",
    ),
    "cli.unknown_action": ("{command} 没有这个操作：{action}", "{command} has no action: {action}"),
    "cli.unknown_command": ("未知命令：{command}", "Unknown command: {command}"),
    # ---------------------------------------------------------------- 参数说明
    "cli.arg.all": ("停止所有由 sgl 管理的服务", "stop every server managed by sgl"),
    "cli.arg.background": (
        "启动后立刻返回，不等待就绪",
        "return immediately, do not wait for readiness",
    ),
    "cli.arg.dashboard": ("启动完成后直接进入监控看板", "open the dashboard once the server is up"),
    "cli.arg.dry_run": (
        "只打印将要执行的 sglang 命令，不真正启动",
        "print the sglang command without starting it",
    ),
    "cli.arg.force": ("跳过优雅退出，直接强杀进程", "skip graceful shutdown and kill the process"),
    "cli.arg.grep": ("只显示包含该字符串的日志行", "only show log lines containing this text"),
    "cli.arg.history": (
        "指标历史保留秒数（看板折线长度）",
        "seconds of metric history to keep (sparkline length)",
    ),
    "cli.arg.host": (
        "监听地址（默认取配置 server.defaults.host）",
        "bind host (defaults to server.defaults.host)",
    ),
    "cli.arg.layout": ("看板布局：grid / ops / perf", "dashboard layout: grid / ops / perf"),
    "cli.arg.log_file": ("自定义日志文件路径", "custom log file path"),
    "cli.arg.model": ("模型路径或 HuggingFace 仓库名", "model path or HuggingFace repo id"),
    "cli.arg.once": (
        "只渲染一帧后退出（适合脚本 / CI）",
        "render one frame and exit (scripting / CI)",
    ),
    "cli.arg.pane": ("只显示指定窗口，逗号分隔", "show only these panes, comma separated"),
    "cli.arg.passthrough": (
        "原样透传给 sglang serve 的额外参数",
        "extra arguments passed through to sglang serve",
    ),
    "cli.arg.port": (
        "端口（默认取配置 server.defaults.port）",
        "port (defaults to server.defaults.port)",
    ),
    "cli.arg.profile": ("使用已保存的模型配置", "use a saved model profile"),
    "cli.arg.raw": ("原样输出，不加颜色与解析", "print raw lines without colour or parsing"),
    "cli.arg.refresh_ms": ("看板刷新间隔（毫秒）", "dashboard refresh interval in milliseconds"),
    "cli.arg.set": (
        "覆盖单个 sglang 参数，可重复：--set tp-size=4",
        "override one sglang flag, repeatable: --set tp-size=4",
    ),
    "cli.arg.sglang_binary": ("指定 sglang 可执行文件路径", "path to the sglang executable"),
    "cli.arg.target": (
        "要停止的服务：端口或名称，留空则停最近一个",
        "server to stop: port or name; empty = last started",
    ),
    "cli.arg.url": ("直接连接已有服务的地址", "connect to an existing server URL"),
    "cli.arg.watch": ("持续刷新列表", "keep refreshing the list"),
    # ---------------------------------------------------------------- 帮助
    "cli.help.serve": ("启动 SGLang 服务", "start an SGLang server"),
    "cli.help.stop": ("停止服务", "stop a server"),
    "cli.help.list": ("列出正在运行的服务", "list running servers"),
    "cli.help.dashboard": ("多窗口实时监控看板", "multi-pane live monitoring dashboard"),
    "cli.help.logs": ("查看 / 跟踪服务日志", "show or follow server logs"),
    "cli.help.config": ("读写配置", "read and write configuration"),
    "cli.help.config_show": ("显示当前配置", "show current configuration"),
    "cli.help.config_set": ("设置一个配置项", "set a configuration value"),
    "cli.help.config_unset": ("清除一个配置项", "unset a configuration value"),
    "cli.help.config_reset": ("恢复默认配置", "reset configuration to defaults"),
    "cli.help.config_path": ("打印配置文件位置", "print the config file location"),
    "cli.help.profile": ("模型配置管理", "manage model profiles"),
    "cli.help.profile_list": ("列出所有配置", "list all profiles"),
    "cli.help.profile_show": ("查看单个配置详情", "show one profile"),
    "cli.help.profile_create": ("新建配置", "create a profile"),
    "cli.help.profile_edit": ("修改配置", "edit a profile"),
    "cli.help.profile_delete": ("删除配置", "delete a profile"),
    "cli.help.profile_duplicate": ("复制配置", "duplicate a profile"),
    "cli.help.profile_export": ("导出配置为 JSON", "export a profile to JSON"),
    "cli.help.profile_import": ("从 JSON 导入配置", "import a profile from JSON"),
    "cli.help.model": ("本地模型管理", "manage local models"),
    "cli.help.model_list": ("列出可用模型", "list available models"),
    "cli.help.model_scan": ("扫描目录发现模型", "scan directories for models"),
    "cli.help.model_rm": ("从最近使用里移除", "forget a recent model"),
    "cli.help.schema": ("sglang 参数表", "sglang argument schema"),
    "cli.help.schema_show": ("查看参数说明", "show argument documentation"),
    "cli.help.schema_list": ("列出全部参数", "list all arguments"),
    "cli.help.schema_groups": ("按分组概览参数", "overview of argument groups"),
    "cli.help.schema_sync": ("从本机 sglang 同步参数表", "sync the schema from local sglang"),
    "cli.help.schema_diff": ("对比参数表与本机 sglang", "diff schema against local sglang"),
    "cli.help.system": ("环境与依赖检查", "environment and dependency checks"),
    "cli.help.system_info": ("打印环境概览", "print environment summary"),
    "cli.help.system_gpu": ("打印 GPU 明细", "print GPU details"),
    "cli.help.system_doctor": ("体检并给出修复建议", "run checks and suggest fixes"),
    "cli.help.lang": ("界面语言", "interface language"),
    "cli.help.lang_list": ("列出可选语言", "list available languages"),
    "cli.help.lang_set": ("设置界面语言", "set the interface language"),
    "cli.help.menu": (
        "进入交互式菜单（不带命令时的默认入口）",
        "open the interactive menu (default entry)",
    ),
    "cli.opt.config_dir": ("使用自定义配置目录", "use a custom config directory"),
    "cli.opt.json": ("以 JSON 输出（机器可读走 stdout）", "emit JSON (machine output on stdout)"),
    "cli.opt.lang": ("界面语言，默认跟随系统", "interface language, auto by default"),
    # ---------------------------------------------------------------- config
    "config.need_key": (
        "请给出配置项，例如 sgl config set server.defaults.port 30000",
        "Missing key, e.g. sgl config set server.defaults.port 30000",
    ),
    "config.need_key_value": ("set 需要 key 和 value 两个参数", "set needs both a key and a value"),
    "config.reset_done": (
        "配置已重置，旧文件备份为 .yaml.bak",
        "Configuration reset; previous file saved as .yaml.bak",
    ),
    "config.set_done": ("已设置 {name}", "Set {name}"),
    "config.title": ("当前配置", "Current configuration"),
    "config.unset_done": ("已清除 {name}", "Unset {name}"),
    # ---------------------------------------------------------------- dashboard
    "dashboard.no_target": ("没有找到可连接的 SGLang 服务", "No reachable SGLang server found"),
    "dashboard.no_target_hint": (
        "先运行 sgl serve，或用 --url / --port 指定已有服务",
        "Run sgl serve first, or point at a running server with --url / --port",
    ),
    "dashboard.once_title": ("SGLang 快照", "SGLang snapshot"),
    "dashboard.unknown_layout": (
        "未知布局：{name}（可选 grid / ops / perf）",
        "Unknown layout: {name} (grid / ops / perf)",
    ),
    "dashboard.unknown_panes": ("未知窗口：{panes}", "Unknown pane(s): {panes}"),
    # ---------------------------------------------------------------- lang
    "lang.available": ("可选：{codes}", "Available: {codes}"),
    "lang.need_code": ("请给出语言代码", "Please provide a language code"),
    "lang.set_done": ("界面语言已设为 {code}", "Interface language set to {code}"),
    "lang.set_hint": (
        "该设置会写入配置，下次启动继续生效",
        "Saved to config; it survives restarts",
    ),
    "lang.title": ("界面语言", "Interface language"),
    "lang.unknown": ("不支持的语言：{code}", "Unsupported language: {code}"),
    # ---------------------------------------------------------------- list / logs
    "list.empty": ("没有发现正在运行的 SGLang 服务", "No running SGLang server found"),
    "list.title": ("SGLang 服务", "SGLang servers"),
    "logs.following": ("跟踪日志 {path}（Ctrl-C 退出）", "Following {path} (Ctrl-C to stop)"),
    "logs.not_found": ("端口 {port} 没有可用的日志文件", "No log file for port {port}"),
    "logs.read_failed": ("读取日志失败：{error}", "Failed to read log: {error}"),
    # ---------------------------------------------------------------- menu
    "menu.command_failed": ("{command} 返回码 {code}", "{command} exited with code {code}"),
    "menu.confirm_stop": ("确定要停止端口 {port} 上的服务吗？", "Stop the server on port {port}?"),
    "menu.doctor": ("环境体检", "Environment check"),
    "menu.lang": ("切换界面语言", "Switch language"),
    "menu.lang_prompt": ("输入语言代码（zh / en）", "Language code (zh / en)"),
    "menu.list": ("查看运行中的服务", "List running servers"),
    "menu.logs": ("查看服务日志", "View server logs"),
    "menu.no_running_server": ("当前没有运行中的服务", "No server is running"),
    "menu.pick_profile": ("选择模型配置", "Pick a model profile"),
    "menu.port_invalid": (
        "{value} 不是合法端口，已用默认值",
        "{value} is not a valid port; using the default",
    ),
    "menu.port_prompt": ("端口", "Port"),
    "menu.profile_model": ("模型路径", "Model path"),
    "menu.profile_name": ("配置名称", "Profile name"),
    "menu.profile_new": ("新建配置…", "New profile…"),
    "menu.profiles": ("模型配置管理", "Manage model profiles"),
    "menu.serve": ("启动一个服务", "Start a server"),
    "menu.start_first": ("要先启动一个服务吗？", "Start one now?"),
    "menu.stop": ("停止服务", "Stop a server"),
    # ---------------------------------------------------------------- model
    "model.discovered_title": ("扫描到的模型", "Discovered models"),
    "model.empty": (
        "没有发现本地模型，试试 sgl model scan --dir /models",
        "No local models found; try sgl model scan --dir /models",
    ),
    "model.not_found": ("没有找到模型 {name}", "Model not found: {name}"),
    "model.recent_title": ("最近使用", "Recently used"),
    "model.removed": ("已从最近使用移除 {name}", "Forgotten {name}"),
    "model.scan_title": ("扫描模型目录 {directory}", "Scanning model directory {directory}"),
    # ---------------------------------------------------------------- profile
    "profile.created": ("已创建配置 {name}", "Created profile {name}"),
    "profile.duplicated": ("已复制为 {name}", "Duplicated to {name}"),
    "profile.empty": (
        "还没有模型配置，运行 sgl profile create <名称> --model <路径>",
        "No profiles yet; run sgl profile create <name> --model <path>",
    ),
    "profile.export_failed": ("导出失败：{error}", "Export failed: {error}"),
    "profile.exported": ("已导出到 {path}", "Exported to {path}"),
    "profile.import_failed": ("导入失败：{error}", "Import failed: {error}"),
    "profile.import_missing": ("文件不存在：{path}", "File not found: {path}"),
    "profile.imported": ("已从 {path} 导入", "Imported from {path}"),
    "profile.need_duplicate": ("请给出要复制的配置名", "Provide the profile to duplicate"),
    "profile.need_model": ("请给出模型路径", "Provide a model path"),
    "profile.need_name": ("请给出配置名称", "Provide a profile name"),
    # ---------------------------------------------------------------- schema
    "schema.added": ("新增 {count} 个参数", "{count} argument(s) added"),
    "schema.diff_hint": (
        "运行 sgl schema sync 更新参数表",
        "Run sgl schema sync to refresh the schema",
    ),
    "schema.groups_title": ("参数分组", "Argument groups"),
    "schema.in_sync": ("参数表与本机 sglang 一致", "Schema matches local sglang"),
    "schema.not_found": ("参数表里没有 {name}", "No such argument in schema: {name}"),
    "schema.removed": ("移除 {count} 个参数", "{count} argument(s) removed"),
    "schema.sync_done": ("参数表已同步（sglang {version}）", "Schema synced (sglang {version})"),
    "schema.sync_failed": ("同步失败：{error}", "Sync failed: {error}"),
    "schema.title": ("SGLang 参数表 · 共 {total} 项", "SGLang schema · {total} arguments"),
    "schema.truncated": (
        "共 {total} 项，仅显示 {shown} 项，用 --limit 调整",
        "{shown} of {total} shown; adjust with --limit",
    ),
    # ---------------------------------------------------------------- serve / stop
    "serve.dry_run_note": ("（--dry-run：没有真正启动进程）", "(--dry-run: nothing was started)"),
    "serve.hint_dashboard": ("试试 sgl dashboard 看实时指标", "Try sgl dashboard for live metrics"),
    "serve.metrics_off_hint": (
        "启动时加 --enable-metrics 才能看到吞吐与 KV 指标",
        "Add --enable-metrics to see throughput and KV metrics",
    ),
    "serve.need_model": ("缺少模型路径", "Missing model path"),
    "serve.need_model_hint": (
        "用 sgl serve <模型路径>，或 sgl serve -p <配置名>；也可以 sgl model scan 先扫一遍",
        "Use sgl serve <model> or sgl serve -p <profile>; sgl model scan can discover local models",
    ),
    "serve.plan": ("启动计划", "Start plan"),
    "serve.started": ("服务已就绪", "Server is ready"),
    "stop.all_done": ("已停止 {count} 个服务", "Stopped {count} server(s)"),
    "stop.done": ("端口 {port} 已停止（{result}）", "Port {port} stopped ({result})"),
    "stop.failed": ("停止端口 {port} 失败：{error}", "Failed to stop port {port}: {error}"),
    "stop.none": ("没有由 sgl 管理的服务在跑", "No sgl-managed server is running"),
    # ---------------------------------------------------------------- system
    "system.doctor_failed": ("体检发现需要处理的问题", "Checks found issues to fix"),
    "system.doctor_ok": ("环境检查通过", "Environment looks good"),
    "system.gpu_none": (
        "没有检测到 GPU；纯 CPU 也能跑，但吞吐会很有限",
        "No GPU detected; CPU-only works but throughput will be limited",
    ),
    "system.gpu_title": ("GPU 明细", "GPU details"),
}


def put(tree: dict, key: str, value: str) -> None:
    parts = key.split(".")
    node = tree
    for part in parts[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            node[part] = nxt
        node = nxt
    node[parts[-1]] = value


def main() -> int:
    added = {"zh": 0, "en": 0}
    for code in ("zh", "en"):
        path = LOCALES / f"{code}.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"{path} 读不了：{exc}")
            return 1
        for key, pair in K.items():
            if key not in _flat(data):
                put(data, key, pair[0] if code == "zh" else pair[1])
                added[code] += 1
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("added", added)
    return 0


def _flat(data: dict, prefix: str = "") -> set[str]:
    out: set[str] = set()
    for k, v in data.items():
        if isinstance(v, dict):
            out |= _flat(v, f"{prefix}{k}.")
        else:
            out.add(f"{prefix}{k}")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
