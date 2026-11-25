import importlib
import json
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from typer.testing import CliRunner

from mokioclaw.core import agent
from mokioclaw.core.checkpoint import (
    CheckpointManager,
    build_recovery_markdown,
    normalize_checkpoint_mode,
    resume_command,
    workspace_manifest,
)


@pytest.mark.parametrize(
    "mode,expected",
    [(None, "light"), ("invalid", "light"), (" LIGHT ", "light"),
     ("strict", "strict"), ("off", "off")],
)
def test_normalize_checkpoint_mode(mode, expected):
    assert normalize_checkpoint_mode(mode) == expected


def test_off_has_no_files_or_git_operations(state, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: pytest.fail("Git must not run"))
    manager = CheckpointManager(state, "Task")
    assert not manager.enabled
    assert manager.save({}) is None
    assert not manager.root.exists()


@pytest.fixture
def checkpoint_state(state):
    if not shutil.which("git"):
        pytest.skip("Git unavailable")
    return replace(state, checkpoint_mode="light")


def test_light_snapshot_restore_and_recovery_guide(checkpoint_state):
    state = checkpoint_state
    (state.workspace / "nested").mkdir()
    file = state.workspace / "nested" / "样例 file.bin"
    file.write_bytes(b"\x00\xfforiginal\r\n")
    (state.workspace / ".gitignore").write_text("nested/\n", encoding="utf-8")
    manager = CheckpointManager(state, "Build a sample")
    event = manager.save(
        {"runtime": state, "attempts": 2, "plan_summary": "Saved plan",
         "todos": [{"id": "todo-1", "content": "Finish", "status": "pending", "note": ""}]},
        latest_node="planner",
    )
    assert event["type"] == "checkpoint_saved"
    payload = json.loads((manager.root / "checkpoint.json").read_text(encoding="utf-8"))
    assert payload["task"] == "Build a sample"
    assert payload["latest_node"] == "planner"
    assert payload["git_commit"]
    assert "runtime" not in payload["state_summary"]
    assert not (manager.root / "state.json").exists()
    assert not (manager.root / "events.jsonl").exists()
    assert {item["path"] for item in payload["workspace_manifest"]} == {
        ".gitignore", "nested/样例 file.bin"
    }
    guide = (manager.root / "RECOVERY.md").read_text(encoding="utf-8")
    for text in ["Build a sample", "running", "nested/样例 file.bin",
                 payload["git_commit"], resume_command(state.workspace)]:
        assert text in guide
    file.unlink()
    (state.workspace / "new.txt").write_text("after snapshot", encoding="utf-8")
    inputs, resumed = manager.load_resume_inputs(state)
    assert file.read_bytes() == b"\x00\xfforiginal\r\n"
    assert not (state.workspace / "new.txt").exists()
    assert inputs["runtime"] is state
    assert inputs["attempts"] == 2
    assert inputs["task"] == "Build a sample"
    assert inputs["plan_summary"] == "Saved plan"
    assert isinstance(inputs["messages"][0], HumanMessage)
    assert resumed["type"] == "checkpoint_resumed"
    assert (manager.root / "checkpoint.json").exists()


def test_strict_preserves_full_messages_and_appends_events(checkpoint_state):
    state = replace(checkpoint_state, checkpoint_mode="strict")
    manager = CheckpointManager(state)
    messages = [
        HumanMessage(content="Task", id="human-1"),
        AIMessage(content="", id="ai-1", tool_calls=[{
            "id": "call-1", "name": "FileReadTool", "args": {"file_path": "sample"}
        }], usage_metadata={"input_tokens": 4, "output_tokens": 2, "total_tokens": 6}),
        ToolMessage(content="contents", tool_call_id="call-1", id="tool-1"),
    ]
    graph_state = {"task": "Task", "runtime": state, "messages": messages,
                   "attempts": 1, "research_notes": "notes", "max_loops": 8,
                   "memory_snapshot": {"runtime": "nested user data"}}
    for step in range(2):
        manager.save(graph_state, latest_node="planner", event={"step": step})
    saved = json.loads((manager.root / "state.json").read_text(encoding="utf-8"))
    assert saved["messages"][1]["data"]["tool_calls"][0]["id"] == "call-1"
    assert "runtime" not in saved
    lines = (manager.root / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["step"] for line in lines] == [0, 1]
    inputs, _ = manager.load_resume_inputs(state, task="Revised task", max_attempts=5)
    assert inputs["messages"] == messages
    assert inputs["task"] == "Revised task"
    assert inputs["max_attempts"] == 5
    assert inputs["max_loops"] == 8
    assert inputs["research_notes"] == "notes"
    assert inputs["memory_snapshot"] == {"runtime": "nested user data"}


def test_snapshot_leaves_project_git_head_and_index_unchanged(checkpoint_state):
    state = checkpoint_state

    def git(*args):
        return subprocess.check_output(["git", "-C", str(state.workspace), *args])

    git("init")
    file = state.workspace / "sample.txt"
    file.write_text("original", encoding="utf-8")
    git("add", "sample.txt")
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "Initial")
    head, index = git("rev-parse", "HEAD"), git("ls-files", "--stage")
    file.write_text("uncommitted", encoding="utf-8")
    manager = CheckpointManager(state, "Task")
    first = manager.save({})["data"]["git_commit"]
    assert manager.save({})["data"]["git_commit"] == first
    file.write_text("changed again", encoding="utf-8")
    manager.load_resume_inputs(state)
    assert file.read_text() == "uncommitted"
    assert git("rev-parse", "HEAD") == head
    assert git("ls-files", "--stage") == index
    assert all(".git" not in Path(item["path"]).parts
               for item in workspace_manifest(state.workspace))


def test_workspace_manifest_and_snapshot_skip_virtualenv_and_cache(checkpoint_state):
    """.venv/node_modules/__pycache__ 等大目录必须被排除，否则快照被拖慢到分钟级。"""
    state = checkpoint_state
    (state.workspace / "real.py").write_text("print(1)", encoding="utf-8")
    for name in (".venv", "node_modules", "__pycache__", ".idea", ".pytest_cache"):
        directory = state.workspace / name
        directory.mkdir()
        (directory / "payload.bin").write_bytes(b"\x00" * 64)
    paths = {item["path"] for item in workspace_manifest(state.workspace)}
    assert "real.py" in paths
    for name in (".venv", "node_modules", "__pycache__", ".idea", ".pytest_cache"):
        assert f"{name}/payload.bin" not in paths
    manager = CheckpointManager(state, "Task")
    manager.save({})
    payload = json.loads((manager.root / "checkpoint.json").read_text(encoding="utf-8"))
    saved_paths = {item["path"] for item in payload["workspace_manifest"]}
    assert "real.py" in saved_paths
    for name in (".venv", "node_modules", "__pycache__", ".idea", ".pytest_cache"):
        assert f"{name}/payload.bin" not in saved_paths
    # 恢复快照不得删除被排除目录里的文件，也不得还原它们。
    (state.workspace / "real.py").unlink()
    (state.workspace / ".venv" / "payload.bin").write_bytes(b"\x01" * 64)
    manager.load_resume_inputs(state)
    assert (state.workspace / "real.py").exists()
    assert (state.workspace / ".venv" / "payload.bin").read_bytes() == b"\x01" * 64


def test_snapshot_retains_raw_bytes_with_git_attributes(checkpoint_state):
    state = checkpoint_state
    (state.workspace / ".gitattributes").write_text("*.txt text eol=lf\n", encoding="utf-8")
    file = state.workspace / "sample.txt"
    file.write_bytes(b"original\r\n")
    manager = CheckpointManager(state, "Task")
    manager.save({})
    file.write_bytes(b"changed\n")
    manager.load_resume_inputs(state)
    assert file.read_bytes() == b"original\r\n"


def test_restore_handles_file_directory_changes(checkpoint_state):
    state = checkpoint_state
    file = state.workspace / "sample"
    file.write_text("original")
    manager = CheckpointManager(state, "Task")
    manager.save({})
    file.unlink()
    file.mkdir()
    (file / "new").write_text("later")
    manager.load_resume_inputs(state)
    assert file.read_text() == "original"


def test_invalid_checkpoint_fails_before_restoring_files(checkpoint_state):
    state = checkpoint_state
    file = state.workspace / "sample"
    file.write_text("original")
    manager = CheckpointManager(state, "Task")
    manager.save({})
    file.write_text("keep this")
    path = manager.root / "checkpoint.json"
    payload = json.loads(path.read_text())
    payload["schema_version"] = 999
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="schema"):
        manager.load_resume_inputs(state)
    assert file.read_text() == "keep this"


def test_missing_checkpoint_has_clear_error(state):
    with pytest.raises(FileNotFoundError, match="checkpoint.json"):
        CheckpointManager.load_resume_inputs(state)


def test_restore_rejects_hard_links_before_mutation(checkpoint_state):
    state = checkpoint_state
    file = state.workspace / "sample"
    file.write_text("saved")
    manager = CheckpointManager(state, "Task")
    manager.save({})
    file.unlink()
    outside = state.workspace.parent / "outside"
    outside.write_text("keep outside")
    try:
        os.link(outside, file)
    except OSError as exc:
        pytest.skip(f"Hard links unavailable: {exc}")
    with pytest.raises(ValueError, match="Hard-linked"):
        manager.load_resume_inputs(state)
    assert outside.read_text() == "keep outside"


def test_agent_failure_saves_recoverable_checkpoint(checkpoint_state, monkeypatch):
    class Workflow:
        def stream(self, inputs, **kwargs):
            yield "updates", {"planner": {"plan_summary": "Plan"}}
            raise RuntimeError("Model unavailable")

    monkeypatch.setattr(agent, "build_workflow", Workflow)
    events = []
    with pytest.raises(RuntimeError, match="Model unavailable"):
        for event in agent.run_agent("Task", checkpoint_state):
            events.append(event)
    assert events[-1]["type"] == "error"
    manager = CheckpointManager(checkpoint_state)
    payload = json.loads((manager.root / "checkpoint.json").read_text())
    assert payload["status"] == "failed"
    assert payload["state_summary"]["plan_summary"] == "Plan"
    assert "Model unavailable" in payload["state_summary"]["last_error"]


def test_resume_command_quotes_spaces():
    command = resume_command(Path("workspace with spaces"))
    assert command.startswith("mokioclaw --resume ")
    assert '"workspace with spaces"' in command or "'workspace with spaces'" in command


def test_recovery_markdown_empty_workspace():
    markdown = build_recovery_markdown({"resume_command": "mokioclaw --resume workspace"})
    assert "empty workspace" in markdown
    assert "mokioclaw --resume workspace" in markdown


@pytest.mark.parametrize("mode", ["light", "strict"])
def test_agent_saves_node_transitions_and_strict_events(checkpoint_state, monkeypatch, mode):
    state = replace(checkpoint_state, checkpoint_mode=mode)

    class Workflow:
        def stream(self, inputs, **kwargs):
            yield "custom", {"event": "model_response", "node": "planner",
                             "message": AIMessage(content="Planning", id="ai-1")}
            yield "updates", {"planner": {"plan_summary": "Plan"}}
            yield "updates", {"verifier": {"passed": True, "attempts": 1}}
            yield "updates", {"final": {"final_answer": "done"}}

    monkeypatch.setattr(agent, "build_workflow", Workflow)
    events = list(agent.run_agent("Task", state))
    assert events[-1]["data"]["final_answer"] == "done"
    saved_events = [event for event in events if event["type"] == "checkpoint_saved"]
    assert len(saved_events) == (5 if mode == "strict" else 4)
    manager = CheckpointManager(state)
    payload = json.loads((manager.root / "checkpoint.json").read_text())
    assert payload["status"] == "completed"
    assert payload["state_summary"]["attempts"] == 1
    if mode == "strict":
        lines = (manager.root / "events.jsonl").read_text().splitlines()
        assert len(lines) == 5


def test_agent_resume_reuses_inputs_and_restores_files(checkpoint_state, monkeypatch):
    state = checkpoint_state
    file = state.workspace / "sample"
    file.write_text("saved")
    CheckpointManager(state, "Saved task").save({"attempts": 3, "plan_summary": "Old plan"})
    file.write_text("changed")
    captured = {}

    class Workflow:
        def stream(self, inputs, **kwargs):
            captured.update(inputs)
            assert file.read_text() == "saved"
            yield "updates", {"verifier": {"passed": True, "attempts": 4}}
            yield "updates", {"final": {"final_answer": "done"}}

    monkeypatch.setattr(agent, "build_workflow", Workflow)
    events = list(agent.run_agent("", state, resume=True))
    assert events[0]["type"] == "checkpoint_resumed"
    assert captured["task"] == "Saved task"
    assert captured["attempts"] == 3
    assert captured["max_attempts"] == 4


def test_cli_resume_flag_needs_no_task(checkpoint_state, monkeypatch):
    cli = importlib.import_module("mokioclaw.cli.app")
    captured = {}

    def run_task(task, state, **kwargs):
        captured.update(task=task, state=state, **kwargs)
        return "Resumed"

    monkeypatch.setattr(cli, "run_task", run_task)
    result = CliRunner().invoke(
        cli.app, ["--resume", str(checkpoint_state.workspace), "--no-trace"]
    )
    assert result.exit_code == 0, result.output
    assert captured["resume"] is True
    assert captured["state"].workspace == checkpoint_state.workspace
    assert captured["state"].checkpoint_mode == "light"


def test_cli_rejects_invalid_checkpoint_mode():
    cli = importlib.import_module("mokioclaw.cli.app")
    result = CliRunner().invoke(cli.app, ["Task", "--checkpoint-mode", "invalid"])
    assert result.exit_code == 2


def test_cli_resume_runs_workflow_after_restoring_snapshot(checkpoint_state, mock_workflow):
    cli = importlib.import_module("mokioclaw.cli.app")
    file = checkpoint_state.workspace / "sample"
    file.write_text("saved")
    CheckpointManager(checkpoint_state, "Finish sample").save({"attempts": 1})
    file.write_text("changed")

    class Actor:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            assert file.read_text() == "saved"
            return AIMessage(content="Restored sample verified")

    mock_workflow(Actor())
    result = CliRunner().invoke(
        cli.app, ["--resume", str(checkpoint_state.workspace), "--no-trace"]
    )
    assert result.exit_code == 0, result.output
    assert "Status: PASSED" in result.stdout
    assert "Restored sample verified" in result.stdout
    payload = json.loads(
        (CheckpointManager(checkpoint_state).root / "checkpoint.json").read_text(encoding="utf-8")
    )
    assert payload["status"] == "completed"
    assert payload["state_summary"]["attempts"] == 2
