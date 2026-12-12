"""使用学习（L4）：启动成功后记住档位和模型。

这两条以前只有数据结构、没有写入方：``use_count`` 永远是 0，
``recent_models.json`` 永远不存在，于是「下次一键复用」全靠用户自己记。
"""

from __future__ import annotations

from pathlib import Path

from sgl_cli.cli.commands import menu
from sgl_cli.cli.commands.server_cmds import _record_usage
from sgl_cli.config.manager import ConfigManager
from sgl_cli.config.profiles import (
    Profile,
    add_recent_model,
    last_successful_run,
    load_builtin_profiles,
    read_runs,
    recent_models,
    record_run,
)
from sgl_cli.i18n import t


def _config(tmp_path: Path) -> ConfigManager:
    cfg = ConfigManager(config_dir=tmp_path / "cfg")
    cfg.load()
    return cfg


def test_record_usage_marks_profile_and_recent_model(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cfg.save_profile(Profile(name="qwen", model_path="/models/Qwen"))

    _record_usage(cfg, cfg.get_profile("qwen"), "/models/Qwen")

    stored = cfg.get_profile("qwen")
    assert stored is not None
    assert stored.use_count == 1
    assert stored.last_used_at is not None
    assert recent_models(cfg.recent_models_file) == ["/models/Qwen"]


def test_record_usage_deduplicates_recent_models(tmp_path: Path) -> None:
    path = tmp_path / "recent.json"
    add_recent_model(path, "/a")
    add_recent_model(path, "/b")
    add_recent_model(path, "/a")
    assert recent_models(path) == ["/a", "/b"]


def test_record_usage_failure_never_raises(tmp_path: Path) -> None:
    class Boom:
        profile_store = object()
        recent_models_file = tmp_path / "recent.json"

        @staticmethod
        def get_profile(_name: str) -> None:
            return None

    # profile_store.mark_used / recent file 写失败都只该记日志，不能把启动带崩。
    _record_usage(Boom(), object(), "/m")


def test_recent_model_prefers_recent_list(tmp_path: Path, monkeypatch) -> None:
    cfg = _config(tmp_path)
    add_recent_model(cfg.recent_models_file, "/models/new")
    monkeypatch.setattr(menu, "get_config", lambda: cfg)
    assert menu._recent_model() == "/models/new"


def test_recent_model_falls_back_to_profile_model(tmp_path: Path, monkeypatch) -> None:
    cfg = _config(tmp_path)
    cfg.save_profile(Profile(name="fallback", model_path="/models/from-profile"))
    monkeypatch.setattr(menu, "get_config", lambda: cfg)
    assert menu._recent_model() == "/models/from-profile"


def test_ensure_profile_model_forks_builtin_and_saves(tmp_path: Path, monkeypatch) -> None:
    cfg = _config(tmp_path)
    profile = next(p for p in load_builtin_profiles(cfg.builtin_profiles_path) if p.builtin)
    assert profile.model_path == ""

    monkeypatch.setattr(menu, "get_config", lambda: cfg)
    monkeypatch.setattr(menu, "_pick_model", lambda _default=None: "/models/Qwen")

    assert menu._ensure_profile_model(profile, cfg) == "/models/Qwen"
    saved = cfg.get_profile(profile.name)
    assert saved is not None
    assert saved.model_path == "/models/Qwen"
    assert saved.builtin is False


def test_ensure_profile_model_keeps_existing_model(tmp_path: Path, monkeypatch) -> None:
    cfg = _config(tmp_path)
    profile = Profile(name="ready", model_path="/models/ready")

    monkeypatch.setattr(menu, "_pick_model", lambda _default=None: "/models/other")

    assert menu._ensure_profile_model(profile, cfg) == "/models/ready"


def test_recent_profiles_sort_before_old_ones(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cfg.save_profile(Profile(name="old", model_path="/m/old"))
    cfg.save_profile(Profile(name="new", model_path="/m/new"))
    cfg.profile_store.mark_used("new")

    names = [p.name for p in cfg.list_profiles() if not p.builtin]
    assert names[0] == "new"


# ------------------------------------------------------------------ 使用历史


def test_record_run_keeps_newest_first_and_dedupes_success(tmp_path: Path) -> None:
    path = tmp_path / "usage_history.json"
    record_run(path, model="/m", profile="qwen", arguments={"--tp-size": 4}, ok=False)
    record_run(path, model="/m", profile="qwen", arguments={"--tp-size": 8}, ok=True)
    record_run(path, model="/m", profile="qwen", arguments={"--tp-size": 2}, ok=True)

    runs = read_runs(path)
    # 同一档位 + 同一模型只留最近一次成功；失败记录不合并（「上次也是这么死的」）
    assert [(r["ok"], r["arguments"]["--tp-size"]) for r in runs] == [(True, 2), (False, 4)]


def test_last_successful_run_filters_by_model_and_profile(tmp_path: Path) -> None:
    path = tmp_path / "usage_history.json"
    record_run(path, model="/a", profile="p1", arguments={"--tp-size": 1}, ok=True)
    record_run(path, model="/b", profile="p2", arguments={"--tp-size": 8}, ok=True)
    record_run(path, model="/b", profile="p2", arguments={"--tp-size": 8}, ok=False)

    assert last_successful_run(path, model="/b") == last_successful_run(path, profile="p2")
    assert last_successful_run(path, model="/b")["arguments"]["--tp-size"] == 8
    assert last_successful_run(path, model="/nope") is None
    assert last_successful_run(path, profile="p1")["arguments"]["--tp-size"] == 1


def test_record_usage_failure_records_but_does_not_mark_used(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cfg.save_profile(Profile(name="qwen", model_path="/models/Qwen"))

    _record_usage(cfg, cfg.get_profile("qwen"), "/models/Qwen", {"--tp-size": 8}, ok=False)

    assert cfg.get_profile("qwen").use_count == 0  # 没起来不算用过
    assert recent_models(cfg.recent_models_file) == []  # 失败不进「最近模型」
    run = read_runs(cfg.usage_history_file)[0]
    assert run["ok"] is False
    assert run["arguments"] == {"--tp-size": 8}


def test_record_usage_success_records_arguments(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cfg.save_profile(Profile(name="qwen", model_path="/models/Qwen"))

    _record_usage(cfg, cfg.get_profile("qwen"), "/models/Qwen", {"--tp-size": 8}, ok=True)

    assert cfg.get_profile("qwen").use_count == 1
    assert last_successful_run(cfg.usage_history_file, model="/models/Qwen")["profile"] == "qwen"


def test_menu_offers_last_run_before_guessing(tmp_path: Path, monkeypatch) -> None:
    """有「这台机器上验证过的」就先问它，别拿通用推算当第一个问题。"""
    cfg = _config(tmp_path)
    record_run(cfg.usage_history_file, model="/models/Qwen", arguments={"--tp-size": 8}, ok=True)
    monkeypatch.setattr(menu, "get_config", lambda: cfg)
    asked: list[str] = []
    monkeypatch.setattr(menu, "confirm", lambda *_a, **_k: asked.append("y") or True)

    assert menu._offer_last_run("/models/Qwen") == {"--tp-size": 8}
    assert asked == ["y"]


def test_menu_last_run_declined_returns_nothing(tmp_path: Path, monkeypatch) -> None:
    cfg = _config(tmp_path)
    record_run(cfg.usage_history_file, model="/models/Qwen", arguments={"--tp-size": 8}, ok=True)
    monkeypatch.setattr(menu, "get_config", lambda: cfg)
    monkeypatch.setattr(menu, "confirm", lambda *_a, **_k: False)

    assert menu._offer_last_run("/models/Qwen") == {}


def test_menu_notes_last_failure_for_profile(tmp_path: Path, monkeypatch) -> None:
    cfg = _config(tmp_path)
    record_run(
        cfg.usage_history_file, model="/m", profile="qwen", arguments={"--tp-size": 8}, ok=False
    )
    monkeypatch.setattr(menu, "get_config", lambda: cfg)
    monkeypatch.setattr(menu, "_when", lambda _stamp: "WHEN")
    lines: list[str] = []
    monkeypatch.setattr(menu, "plain", lambda message: lines.append(message))

    menu._note_last_failure("qwen")
    assert lines == [f"  [yellow]{t('menu.last_run_failed', when='WHEN')}[/yellow]"]

    # 最近一次成功过就别吓唬人
    lines.clear()
    record_run(
        cfg.usage_history_file, model="/m", profile="qwen", arguments={"--tp-size": 8}, ok=True
    )
    menu._note_last_failure("qwen")
    assert lines == []
