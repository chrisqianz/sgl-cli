#!/usr/bin/env python3
"""真 TTY 下驱动新主菜单，验证"复刻 vllm-cli 的主页面 + 操作方式"确实可用。

为什么必须有这个脚本：主菜单是**程序的主入口**，而 pytest 里只能用 monkeypatch
把 inquirer 换掉 —— 换掉之后测的是我的假 inquirer，不是真交互。inquirer 依赖
tcgetattr/tcsetattr，没有 pty 就直接抛错，非 TTY 的 CI 跑不了，所以单独留这个脚本
手动跑（``.venv/bin/python scripts/check_menu_pty.py``）。

覆盖的是新菜单的形状：

* 主页面：块字符字标、副标题、版本、tagline、GPU 面板、系统信息面板、作者邮箱；
* 主菜单的全部任务项（项数与文案都从 ``menu._MENU_ITEMS`` + 语言包算，
  加一项菜单不用回来改本脚本 —— 旧版把“8 项”与方向键次数写死，
  加一个菜单项就直接 EIO 假死）；
* 走通两条真实流程：系统信息 → 系统概览，设置 → 列表 → 返回，最后退出；
* 中英两份语言包都跑一遍 —— 菜单显示译文、内部按动作键分发，语言切换不能改坏流程。

选择逻辑是：光标停在哪一项，Enter 就选哪一项（``prompt_toolkit`` 的
``Path 3: prompt_toolkit 渲染 + Enter 确认``），所以这里发的键就是"方向键 + 回车"。
"""

from __future__ import annotations

import json
import os
import pty
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
SRC = PROJECT / "src"
#: 解释器：默认项目自己的 ``.venv``；换机器跑（例如只有系统 python 的 Linux 服务器）
#: 时用 ``SGL_CLI_PYTHON=/path/to/python scripts/check_menu_pty.py`` 指过去 ——
#: 这个脚本要在真 pty 下跑真菜单，硬绑一台机器的 .venv 就等于只在一台机器上有效。
PYTHON = Path(os.environ.get("SGL_CLI_PYTHON") or (PROJECT / ".venv" / "bin" / "python"))

DOWN = "\x1b[B"
ENTER = "\r"
CTRL_C = "\x03"


#: 主菜单固定项（无活跃服务时）。文案直接取语言包，顺序取 ``menu._MENU_ITEMS``，
#: 所以下面的方向键次数也是算出来的 —— 写死过一次，加一项就假死过一次。
def _menu_labels(lang: str) -> list[str]:
    sys.path.insert(0, str(SRC))
    from sgl_cli.cli.commands import menu as menu_module

    path = SRC / "sgl_cli" / "i18n" / "locales" / f"{lang}.json"
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"读语言包失败 {path}：{exc}") from exc
    labels: list[str] = []
    for _action, key in menu_module._MENU_ITEMS:
        section, _, name = key.partition(".")
        labels.append(data[section][name])
    return labels


# 每种语言下主页面必须出现的东西（语言无关的锚点写在 ``_COMMON_EXPECT`` 里）。
EXPECT = {
    "en": {
        "menu_title": "Main menu",
        "subtitle": "multi-pane live monitoring",
        "tagline": "Unified SGLang console",
        "system_panel": "System info",
        "gpu_panel": "GPU",
        "goodbye": "Left sgl-cli",
        "press_enter": "Press Enter to continue",
    },
    "zh": {
        "menu_title": "主菜单",
        "subtitle": "多窗口实时监控",
        "tagline": "SGLang 统一控制台",
        "system_panel": "系统信息",
        "gpu_panel": "GPU",
        "goodbye": "已退出 sgl-cli",
        "press_enter": "按回车继续",
    },
}

#: 与语言无关、但主页面必须有：联系方式（2026-12-12 起用仓库地址，邮箱按用户要求撤下）
#: 与包版本一致。

_COMMON_EXPECT = ["github.com/chrisqianz/sgl-cli"]


def run_menu(
    lang: str,
    keys: list[str],
    home: Path,
    *,
    cols: int = 112,
    rows: int = 44,
    argv: list[str] | None = None,
) -> str:
    """在真 pty 里跑交互界面，按顺序发 ``keys``，返回去掉 ANSI 的全部输出。

    Args:
        argv: 要跑的命令；默认 ``python -m sgl_cli``（主菜单）。参数表单这类
            「菜单里一层」的屏用 ``-c`` 直接驱动，省掉一路方向键走到入口的脆键。
    """
    env = {
        "HOME": str(home),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(SRC),
        "TERM": "xterm-256color",
        "LANG": "zh_CN.UTF-8" if lang == "zh" else "en_US.UTF-8",
        "LC_ALL": "zh_CN.UTF-8" if lang == "zh" else "en_US.UTF-8",
        "SGL_CLI_FIRST_RUN": "0",  # 首启向导会自己抢一次输入，这里要的是主菜单
    }
    command = argv or [str(PYTHON), "-m", "sgl_cli"]
    pid, fd = pty.fork()
    if pid == 0:  # pragma: no cover - 子进程
        os.chdir(str(PROJECT))
        os.execvpe(str(command[0]), [str(part) for part in command], env)
        os._exit(127)

    chunks: list[str] = []
    try:
        import fcntl
        import struct
        import termios

        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
    except Exception:  # noqa: BLE001 - 窗口大小只是加分项
        pass

    def _answer(data: bytes) -> None:
        """替终端回话。

        rich 与 prompt_toolkit 启动时会先发一串终端查询：XTGETTCAP
        （``ESC P +q <hex> ESC \\``）和光标位置查询 ``ESC[6n``。父端不应，
        子进程就坐在那儿等 —— 屏幕上一个字都不会出（踩过这个坑）。
        """
        if b"\x1b[6n" in data:
            os.write(fd, b"\x1b[1;1R")
        for _ in range(data.count(b"\x1bP+q")):
            os.write(fd, b"\x1bP0+r\x1b\\")

    def read_some(timeout: float = 0.4) -> None:
        import select

        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                ready, _, _ = select.select([fd], [], [], 0.05)
                if not ready:
                    continue
                data = os.read(fd, 65536)
            except (OSError, BlockingIOError):
                return
            if not data:
                return
            chunks.append(data.decode("utf-8", errors="replace"))
            _answer(data)

    read_some(1.5)  # 主页面
    for key in keys:
        try:
            os.write(fd, key.encode())
        except OSError:
            # 子进程已经退了（比如 Ctrl-C 走到底）：继续发键就是 EIO。
            # 屏幕上已经拿到的内容照样参与断言，别让整个检查挂在写操作上。
            break
        read_some(0.6 if key == ENTER else 0.25)
    read_some(0.8)
    try:
        os.kill(pid, 15)
    except ProcessLookupError:
        pass
    os.waitpid(pid, 0)
    os.close(fd)

    text = "".join(chunks)
    text = re.sub(r"\x1b\][^\x07]*\x07", "", text)
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text)
    return re.sub(r"\x1b[()][A-Z0-9]", "", text)


def _home(tmp: Path) -> Path:
    """干净 HOME：没有真配置，所以看到的就是内置档位 + 默认配置。

    内置档位来自包里的 ``config/data/builtin_profiles.json``，不读 HOME，
    所以这里不需要往假家里拷任何东西 —— 拷了反而会让“首次运行”与真环不一致。
    """
    home = tmp / "home"
    (home / ".sgl").mkdir(parents=True, exist_ok=True)
    return home


#: 参数表单屏用的合成参数表：真机上那 548 条来自本机 sglang，这台机器没装也得能
#: 检查这一屏 —— 这一屏漏过的 bug 是 ``[dim]`` 标签直接打在屏幕上。
_ARGFORM_TABLE_ARGS = {
    f"--flag-{i:03d}": {
        "type": "int" if i % 3 == 0 else ("bool" if i % 3 == 1 else "str"),
        "group": ["model", "serving", "parallel", "schedule", "advanced"][i % 5],
        "help": f"Synthetic parameter number {i} for the pty check.",
        "flags": [f"--flag-{i:03d}"],
    }
    for i in range(50)
}


def _synced_home(tmp: Path, lang_home: str) -> Path:
    """造一个「同步过参数表」的 HOME：表头该说 sglang 1.0.0，而不是随包精简表。"""
    home = tmp / lang_home
    config = home / ".config" / "sgl-cli"
    config.mkdir(parents=True, exist_ok=True)
    (config / "sglang_arguments.json").write_text(
        json.dumps(
            {
                "version": 1,
                "source": "synced-1.0.0",
                "sglang_version": "1.0.0",
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "arguments": _ARGFORM_TABLE_ARGS,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    # 钉住 binary（空串 = 用户显式「不用 sglang」，是 ``sgl config set sglang.binary ""``
    # 能造出来的真状态）：这一屏要验的是「同步过的表在真终端上长什么样」，不是自动
    # 同步本身。装了 sglang 的机器上自动同步要跑几秒 ``sglang serve --help``，而下面
    # 发键是不等屏幕的 —— 远端实测 Ctrl-C 正好落进同步里，KeyboardInterrupt 掀掉整屏，
    # 14 项断言一起红（跟渲染毫无关系）。同步路径由单测与远端冒烟覆盖。
    (config / "config.yaml").write_text("sglang:\n  binary: ''\n", encoding="utf-8")
    return home


def run_argform(lang: str, home: Path) -> str:
    """真 pty 里打开参数表单（分组屏），只看不改：进一个分组然后 Ctrl-C 退。"""
    snippet = (
        "import sys\n"
        "from sgl_cli.ui.argform import browse_arguments\n"
        "try:\n"
        "    browse_arguments({}, title='编辑参数 · check')\n"
        "except KeyboardInterrupt:\n"
        "    sys.exit(130)  # Ctrl-C 走 sgl 入口那套约定（EXIT_INTERRUPT），别留裸 traceback\n"
    )
    return run_menu(
        lang,
        [DOWN, DOWN, ENTER] + [CTRL_C] * 6,  # 前两行是 搜索 / 直接敲，第三行起是分组
        home,
        argv=[str(PYTHON), "-c", snippet],
    )


def run_argform_unset(lang: str, home: Path) -> str:
    """真 pty 里对一条**已设值**的 int 参数走到「取消设置」菜单。

    真机事故：档位里的数字参数删不掉 —— 表单里只有一个回填现值的输入框，
    删除入口不存在。这里的键序就是用户的手：搜索 → 输名字 → 选中 →
    动作菜单出现。断言在 ``_unset_checks``。
    """
    snippet = (
        "import sys\n"
        "from sgl_cli.ui.argform import browse_arguments\n"
        "try:\n"
        "    browse_arguments({'--flag-000': 7}, title='编辑参数 · unset')\n"
        "except KeyboardInterrupt:\n"
        "    sys.exit(130)  # 同上\n"
    )
    return run_menu(
        lang,
        [ENTER, "flag-000", ENTER, ENTER] + [CTRL_C] * 8,
        home,
        argv=[str(PYTHON), "-c", snippet],
    )


def _unset_checks(lang: str, out: str) -> list[tuple[str, bool, str]]:
    """动作菜单必须真在屏幕上、方向键选得到 —— 不是藏在某个输入手势里。"""
    from sgl_cli.i18n.manager import I18nManager

    i18n = I18nManager(lang)
    needles = {
        "当前值看得见": i18n.get("argform.value_actions", flag="", value="7").strip(),
        "「取消设置」是选项": i18n.get("argform.unset_action"),
        "「改值」是选项": i18n.get("argform.change_value"),
    }
    return [(label, needle in out, f"屏幕上没有 {needle!r}") for label, needle in needles.items()]


def _argform_checks(lang: str, home: Path, out: str) -> list[tuple[str, bool, str]]:
    """这一屏的断言：标签不能泄漏、表头那行小字与分组计数都得在。

    期望文案直接拿语言包模板算（不是硬编码 "50 条参数"）：随包底表以后加参数、
    换语言措辞，这个检查都不该跟着改；表头少了一块信息才该红。
    """
    from sgl_cli.config.schemas import SchemaManager
    from sgl_cli.i18n.manager import I18nManager

    rows = [line.strip() for line in out.splitlines() if line.strip()]
    leaked = [row for row in rows if "[dim]" in row or "[/dim]" in row]
    count_rows = [row for row in rows if re.search(r"\d+/\d+", row)]

    i18n = I18nManager(lang)
    schema = SchemaManager(config_dir=home / ".config" / "sgl-cli")
    note = i18n.get(
        "argform.table_note",
        count=len(schema.list_all_arguments()),
        version="1.0.0",
        source=i18n.get("argform.source_synced"),
    )
    return [
        (
            "无 [dim] 标签泄漏",
            not leaked,
            f"屏幕上出现字面量标签：{leaked[:3]}",
        ),
        (
            "表头标出参数数与版本",
            note in out,
            f"表头没有 {note!r}：{[r for r in rows if 'sglang' in r or '条参数' in r][:2]}",
        ),
        (
            "分组计数看得见",
            bool(count_rows),
            "没有一行形如 0/10 的分组计数",
        ),
    ]


def main() -> int:
    import tempfile

    sys.path.insert(0, str(SRC))
    from sgl_cli import __version__
    from sgl_cli.cli.commands import menu as menu_module

    if not PYTHON.exists():
        print(
            f"找不到解释器 {PYTHON}；换机器跑用 SGL_CLI_PYTHON=/path/to/python 指过去"
            "（要带 rich 与 inquirer）",
            file=sys.stderr,
        )
        return 1

    # 菜单项顺序就是方向键次数：加一项菜单不用回来改这里（同上，写死过一次就假死过一次）。
    actions = [action for action, _key in menu_module._MENU_ITEMS]

    def walk(action: str) -> str:
        return DOWN * actions.index(action)

    # 设置屏行数从真表算，以后加一项设置不用回来改脚本：
    # 可编辑项 + 「恢复默认配置」 + 「← 返回」，光标停在第 0 项，走到返回就是 N-1 下。
    settings_back = len(menu_module._SETTINGS_ITEMS) + 1

    failures = 0
    with tempfile.TemporaryDirectory() as tmpname:
        tmp = Path(tmpname)
        for lang in ("en", "zh"):
            items = _menu_labels(lang)
            expect = EXPECT[lang]
            # 光标从第 0 项起：走到系统信息，回车（子菜单再回车选第一项=概览），
            # 概览后 pause 吃一个回车；回主菜单后走到设置，进设置后一路到
            # 最后一项「← 返回」回车退出设置；再走到退出项结束整个循环。
            keys = [
                ENTER,  # 主页面末尾的"按回车继续"
                walk("system_info"),
                ENTER,
                ENTER,
                ENTER,  # 系统信息 → 系统概览 → 停一下
                walk("settings"),
                ENTER,
                DOWN * settings_back,
                ENTER,  # 设置 → 返回
                walk("quit"),
                ENTER,  # 退出
            ]
            out = run_menu(lang, keys, _home(tmp))

            checks: list[tuple[str, list[str]]] = [
                ("主页面字标下三行", [expect["subtitle"], expect["tagline"], f"v{__version__}"]),
                ("主页面面板", [expect["system_panel"], expect["gpu_panel"], *_COMMON_EXPECT]),
                ("主菜单标题", [expect["menu_title"]]),
                (f"主菜单 {len(items)} 项", items),
                ("流程与退出", [expect["press_enter"], expect["goodbye"]]),
            ]
            for label, needles in checks:
                missing = [needle for needle in needles if needle not in out]
                if missing:
                    failures += 1
                    print(f"✗ {lang} {label} 缺少：{missing}")
                else:
                    print(f"✓ {lang} {label}")

            for bad in ("Traceback", "KeyError", "MissingSummary", "UnicodeDecodeError"):
                if bad in out:
                    failures += 1
                    print(f"✗ {lang} 输出里出现 {bad}")
            # 只选到"系统概览"，不该顺手把破坏性操作也跑了
            if expect["goodbye"] not in out:
                failures += 1
                print(f"✗ {lang} 没走到退出分支（菜单循环可能提前崩了）")

            # 参数表单（分组屏）：inquirer 自己画列表，样式标签会原样打在屏幕上，
            # 只有真 pty 看得见 —— 真机上露出过 ``模型  [dim]0/44[/dim]``。
            form_home = _synced_home(tmp, f"home-{lang}")
            form = run_argform(lang, form_home)
            for label, ok, detail in _argform_checks(lang, form_home, form):
                if ok:
                    print(f"✓ {lang} 参数表单 {label}")
                else:
                    failures += 1
                    print(f"✗ {lang} 参数表单 {label}：{detail}")
            if "Traceback" in form:
                failures += 1
                print(f"✗ {lang} 参数表单输出里出现 Traceback")

            # 「取消设置」屏：真机事故是已设值的数字参数删不掉（表单里只有回填
            # 现值的输入框）。删除必须像这里断言的那样，是真终端上看得见的选项。
            unset = run_argform_unset(lang, form_home)
            for label, ok, detail in _unset_checks(lang, unset):
                if ok:
                    print(f"✓ {lang} 取消设置 {label}")
                else:
                    failures += 1
                    print(f"✗ {lang} 取消设置 {label}：{detail}")
            if "Traceback" in unset:
                failures += 1
                print(f"✗ {lang} 取消设置输出里出现 Traceback")

    print("菜单 OK" if failures == 0 else f"菜单异常：{failures} 项")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
