import json
import re
from pathlib import Path

import pytest

from mokioclaw.core.session import (
    MAX_SESSION_CONTEXT,
    MAX_TURN_CONTENT,
    SESSION_FILE,
    SESSION_ROOT,
    SESSION_SUMMARY_FILE,
    append_assistant_turn,
    append_user_turn,
    build_session_context,
    load_or_create_session,
    save_session,
)

UUID_PATTERN = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
)


def session_path(workspace):
    return Path(workspace) / SESSION_ROOT / SESSION_FILE


def summary_path(workspace):
    return Path(workspace) / SESSION_ROOT / SESSION_SUMMARY_FILE


def test_load_or_create_persists_a_fresh_session(tmp_path):
    first = load_or_create_session(tmp_path)
    assert UUID_PATTERN.fullmatch(first["session_id"])
    assert first["turn_index"] == 0
    assert first["recent_turns"] == []
    assert first["created_at"]
    assert first["updated_at"]
    assert session_path(tmp_path).is_file()
    second = load_or_create_session(tmp_path)
    assert second["session_id"] == first["session_id"]


def test_load_or_create_restores_recorded_turns(tmp_path):
    session = load_or_create_session(tmp_path)
    append_user_turn(session, "hello")
    save_session(tmp_path, session)
    reloaded = load_or_create_session(tmp_path)
    assert reloaded["turn_index"] == 1
    assert reloaded["recent_turns"][0]["content"] == "hello"
    assert reloaded["recent_turns"][0]["role"] == "user"


def test_load_or_create_recovers_from_corrupt_json(tmp_path):
    path = session_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    session = load_or_create_session(tmp_path)
    assert UUID_PATTERN.fullmatch(session["session_id"])
    assert list(path.parent.glob("session.json.corrupt-*")), "corrupt file must be preserved"


def test_append_user_turn_returns_incrementing_turn_numbers(tmp_path):
    session = load_or_create_session(tmp_path)
    assert append_user_turn(session, "first") == 1
    assert append_user_turn(session, "second") == 2
    assert session["turn_index"] == 2
    assert [turn["turn"] for turn in session["recent_turns"]] == [1, 2]
    assert all(turn["role"] == "user" and turn["timestamp"] for turn in session["recent_turns"])


def test_append_user_turn_truncates_oversized_content(tmp_path):
    session = load_or_create_session(tmp_path)
    append_user_turn(session, "x" * (MAX_TURN_CONTENT * 2))
    assert len(session["recent_turns"][-1]["content"]) <= MAX_TURN_CONTENT


def test_append_assistant_turn_records_route_and_summary(tmp_path):
    session = load_or_create_session(tmp_path)
    turn = append_user_turn(session, "写一个脚本")
    append_assistant_turn(session, turn=turn, route="workflow", content="done", summary="已生成")
    entry = session["recent_turns"][-1]
    assert entry["role"] == "assistant"
    assert entry["route"] == "workflow"
    assert entry["content"] == "done"
    assert entry["summary"] == "已生成"
    assert entry["turn"] == turn
    append_assistant_turn(session, turn=2, route="chat", content="hi")
    assert session["recent_turns"][-1]["route"] == "chat"


@pytest.mark.parametrize("route", ["unknown", "", None])
def test_append_assistant_turn_rejects_invalid_routes(tmp_path, route):
    session = load_or_create_session(tmp_path)
    with pytest.raises(ValueError, match="route"):
        append_assistant_turn(session, turn=1, route=route, content="x")


def test_recent_turns_are_bounded(tmp_path):
    session = load_or_create_session(tmp_path)
    for index in range(120):
        append_user_turn(session, f"turn-{index}")
    assert len(session["recent_turns"]) == 100
    assert session["recent_turns"][-1]["content"] == "turn-119"


def test_save_session_writes_json_and_summary(tmp_path):
    session = load_or_create_session(tmp_path)
    append_user_turn(session, "你好")
    append_assistant_turn(session, turn=1, route="chat", content="你好！", summary="问候")
    save_session(tmp_path, session)
    assert session_path(tmp_path).is_file()
    on_disk = json.loads(session_path(tmp_path).read_text(encoding="utf-8"))
    assert on_disk == session
    summary = summary_path(tmp_path).read_text(encoding="utf-8")
    assert session["session_id"] in summary
    assert "问候" in summary
    assert "[user]" in summary and "[assistant/chat]" in summary


def test_build_session_context_includes_header_files_and_turns(tmp_path):
    (tmp_path / "main.py").write_text("print('hi')", encoding="utf-8")
    session = load_or_create_session(tmp_path)
    append_user_turn(session, "运行测试")
    append_assistant_turn(session, turn=1, route="workflow", content="passed", summary="测试通过")
    context = build_session_context(tmp_path, session)
    assert context.startswith(f"session_id: {session['session_id']}\nturn_index: 1")
    assert "main.py" in context
    assert "[user]" in context and "运行测试" in context
    assert "[assistant/workflow]" in context and "测试通过" in context
    assert len(context) <= MAX_SESSION_CONTEXT


def test_build_session_context_creates_session_when_missing(tmp_path):
    context = build_session_context(tmp_path)
    assert "session_id:" in context
    assert "turn_index: 0" in context
    assert session_path(tmp_path).is_file()


def test_build_session_context_excludes_metadata_directory(tmp_path):
    (tmp_path / "real.txt").write_text("x", encoding="utf-8")
    session = load_or_create_session(tmp_path)
    append_user_turn(session, "hi")
    context = build_session_context(tmp_path, session)
    assert "real.txt" in context
    assert SESSION_FILE not in context
    assert SESSION_SUMMARY_FILE not in context


def test_build_session_context_skips_virtualenv_and_cache_dirs(tmp_path):
    """含 .venv/node_modules/__pycache__ 的大目录不得进入文件清单（否则遍历拖慢到分钟级）。"""
    (tmp_path / "main.py").write_text("x", encoding="utf-8")
    for name in (".venv", "node_modules", "__pycache__", ".idea", ".pytest_cache"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "payload.bin").write_bytes(b"\x00" * 64)
    session = load_or_create_session(tmp_path)
    context = build_session_context(tmp_path, session)
    assert "main.py" in context
    for name in (".venv", "node_modules", "__pycache__", ".idea", ".pytest_cache"):
        assert f"{name}/payload.bin" not in context
        assert name not in context


def test_build_session_context_respects_budget_under_load(tmp_path):
    for index in range(30):
        (tmp_path / (f"file-{index}" + "x" * 60 + ".txt")).write_text("x", encoding="utf-8")
    session = load_or_create_session(tmp_path)
    for index in range(12):
        append_user_turn(session, f"内容 {index} " + "长" * 3000)
    context = build_session_context(tmp_path, session)
    assert len(context) <= MAX_SESSION_CONTEXT
    assert context.startswith("session_id:")
    assert "workspace_files:" in context
    assert "recent_turns:" in context


def test_context_keeps_most_recent_turns_when_over_budget(tmp_path):
    session = load_or_create_session(tmp_path)
    for index in range(12):
        append_user_turn(session, f"轮次-{index} " + "内容" * 1500)
    context = build_session_context(tmp_path, session)
    assert "轮次-11" in context
    assert len(context) <= MAX_SESSION_CONTEXT
