"""Unit tests for Phase 1 enhancements: GlobTool, FileReadTool line numbers,
Notepad layered-memory unification, Verifier tools, and TraceRecorder token metrics."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import ToolException

from mokioclaw.core.trace import TraceRecorder
from mokioclaw.graph import nodes
from mokioclaw.graph.memory import build_layered_memory, read_notepad
from mokioclaw.tools.file_tools import FileReadTool, FileWriteTool
from mokioclaw.tools.glob_tool import GlobTool
from mokioclaw.tools.grep_tool import GrepTool
from mokioclaw.tools.notepad_tools import NotepadAppendTool
from mokioclaw.tools.registry import build_tools, build_verifier_tools


def test_glob_tool_matches_and_skips_ignored_dirs(state):
    FileWriteTool(state).run("src/app.py", "print(1)\n")
    FileWriteTool(state).run("src/utils/helper.py", "print(2)\n")
    FileWriteTool(state).run("README.md", "# hi\n")
    (state.workspace / ".venv" / "lib").mkdir(parents=True)
    (state.workspace / ".venv" / "lib" / "dep.py").write_text("x = 1\n", encoding="utf-8")
    (state.workspace / "__pycache__").mkdir()
    (state.workspace / "__pycache__" / "app.pyc").write_bytes(b"bin")

    py_files = GlobTool(state).run("**/*.py")
    assert py_files.splitlines() == ["src/app.py", "src/utils/helper.py"]
    assert ".venv" not in py_files

    truncated = GlobTool(state).run("**/*", head_limit=2)
    assert "[results truncated]" in truncated

    with pytest.raises(ToolException):
        GlobTool(state).run("*.py", path="../outside")


def test_grep_tool_skips_virtualenv_and_cache_dirs(state):
    FileWriteTool(state).run("main.py", "NEEDLE = 1\n")
    (state.workspace / ".venv").mkdir()
    (state.workspace / ".venv" / "ignored.py").write_text("NEEDLE = 2\n", encoding="utf-8")

    output = GrepTool(state).run("NEEDLE")
    assert "main.py:1:NEEDLE = 1" in output
    assert ".venv" not in output


def test_file_read_tool_line_numbers_opt_in(state):
    FileWriteTool(state).run("demo.txt", "alpha\nbeta\ngamma\n")
    assert FileReadTool(state).run("demo.txt", offset=1, limit=2) == "beta\ngamma\n"
    numbered = FileReadTool(state).run("demo.txt", offset=1, limit=2, line_numbers=True)
    assert numbered == "2| beta\n3| gamma\n"


def test_build_tools_backward_compatible_and_verifier_includes_notepad_and_glob(state):
    assert len(build_tools(state)) == 5
    assert "GlobTool" in {t.name for t in build_tools(state, include_glob=True)}
    verifier_names = {t.name for t in build_verifier_tools(state)}
    assert verifier_names == {"FileReadTool", "GrepTool", "GlobTool", "NotepadReadTool"}


def test_layered_memory_reads_internal_notepad_and_merges_legacy(state):
    NotepadAppendTool(state).run("Key decision: use SQLite WAL mode")
    doc = read_notepad(state)
    assert doc["exists"] is True
    assert "SQLite WAL mode" in doc["content"]

    memory = build_layered_memory({"runtime": state})
    assert memory["history_summary_store"]["notepad_exists"] is True
    assert "SQLite WAL mode" in memory["history_summary_store"]["notepad"]

    # When both NOTEPAD.md and .mokioclaw/notepad.md exist, both contents are merged.
    (state.workspace / "NOTEPAD.md").write_text("Legacy note", encoding="utf-8")
    merged = read_notepad(state)
    assert "Legacy note" in merged["content"]
    assert "SQLite WAL mode" in merged["content"]


def test_verifier_node_can_invoke_notepad_read_and_glob(state, monkeypatch):
    NotepadAppendTool(state).run("Verified invariant: port=8080")
    FileWriteTool(state).run("app.py", "PORT = 8080\n")

    responses = iter(
        [
            AIMessage(
                content="Checking notepad and files",
                tool_calls=[
                    {"name": "NotepadReadTool", "args": {}, "id": "np-1", "type": "tool_call"},
                    {
                        "name": "GlobTool",
                        "args": {"pattern": "*.py"},
                        "id": "gl-1",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(
                content=json.dumps(
                    {
                        "passed": True,
                        "reason": "Checked notepad and app.py",
                        "checks": [{"name": "files", "passed": True, "detail": "ok"}],
                        "recommended_next_instruction": "",
                    }
                )
            ),
        ]
    )

    class FakeModel:
        def __init__(self):
            self.histories = []

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            self.histories.append(list(messages))
            return next(responses)

    fake = FakeModel()
    monkeypatch.setattr(nodes, "create_model", lambda: fake)
    result = nodes.verifier_node(
        {
            "task": "Verify app",
            "runtime": state,
            "acceptance_criteria": ["app.py exists"],
            "verification_commands": [],
            "todos": [],
            "attempts": 0,
            "max_attempts": 3,
        }
    )
    assert result["passed"] is True
    tool_msgs = fake.histories[1][-2:]
    assert all(msg.status == "success" for msg in tool_msgs)
    assert "port=8080" in tool_msgs[0].content
    assert "app.py" in tool_msgs[1].content


def test_trace_recorder_aggregates_token_usage_and_cache_rate(state):
    traced = replace(state, trace_mode="on", trace_id="token-trace")
    recorder = TraceRecorder(traced, "Token test")
    recorder.start({"task": "Token test", "runtime": traced})
    recorder.record_custom_event(
        {
            "type": "model_response",
            "node": "planner",
            "data": {
                "message": AIMessage(
                    content="plan",
                    usage_metadata={
                        "input_tokens": 1000,
                        "output_tokens": 200,
                        "total_tokens": 1200,
                        "input_token_details": {"cache_read": 600, "cache_creation": 100},
                    },
                )
            },
        }
    )
    recorder.record_custom_event(
        {
            "type": "model_response",
            "node": "codeAgent",
            "data": {
                "message": {
                    "token_usage": {
                        "input_tokens": 500,
                        "output_tokens": 150,
                        "input_token_details": {"cache_read": 150},
                    }
                }
            },
        }
    )
    overview = recorder.end(status="completed", latest_node="final", final_state={})
    assert overview["token_usage_by_node"]["planner"]["cache_hit_rate"] == 0.6
    assert overview["token_usage_total"] == {
        "calls": 2,
        "input_tokens": 1500,
        "output_tokens": 350,
        "cache_read": 750,
        "cache_creation": 100,
        "cache_hit_rate": 0.5,
    }
    timeline = (recorder.root / "timeline.md").read_text(encoding="utf-8")
    assert "## Token Usage" in timeline
    assert "50.0%" in timeline
