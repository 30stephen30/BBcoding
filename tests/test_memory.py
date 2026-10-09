import json
from copy import deepcopy

import pytest
from langchain_core.tools import ToolException

from mokioclaw.graph.memory import (
    RULES_LAYER,
    _short_text,
    _trim_handoffs,
    build_layered_memory,
    format_input_with_memory,
    format_layered_memory_for_prompt,
    memory_event,
    read_history_summary,
    read_notepad,
)


def test_missing_documents_use_defaults_without_writing(state):
    memory = build_layered_memory({"runtime": state})
    assert memory["rules"] == RULES_LAYER
    assert memory["working_memory"]["node"] == "graph"
    assert memory["working_memory"]["task"] == ""
    assert memory["working_memory"]["session_id"] == ""
    assert memory["working_memory"]["session_turn"] == 0
    assert memory["working_memory"]["attempts"] == 0
    assert memory["working_memory"]["max_attempts"] == 3
    history = memory["history_summary_store"]
    assert history["history_path"] == "HISTORY_SUMMARY.md"
    assert history["notepad_path"] == "NOTEPAD.md"
    assert not history["history_exists"]
    assert not history["notepad_exists"]
    assert history["history_summary"] == history["notepad"] == ""
    assert list(state.workspace.iterdir()) == []


def test_workspace_documents_and_current_history(state):
    (state.workspace / "NOTEPAD.md").write_text("决定：使用 UTF-8", encoding="utf-8")
    (state.workspace / "HISTORY_SUMMARY.md").write_text("Prior task completed", encoding="utf-8")
    graph_state = {"runtime": state, "context_summary": "Continue implementation"}
    memory = build_layered_memory(graph_state)
    history = memory["history_summary_store"]
    assert history["history_exists"] and history["notepad_exists"]
    assert history["history_summary"] == "Prior task completed"
    assert history["notepad"] == "决定：使用 UTF-8"
    assert history["context_summary"] == "Continue implementation"
    graph_state["history_summary"] = "Latest runtime summary"
    updated = build_layered_memory(graph_state)
    assert updated["history_summary_store"]["history_summary"] == "Latest runtime summary"
    prompt = format_layered_memory_for_prompt(updated)
    assert json.loads(prompt) == updated
    assert "决定" in prompt
    assert read_history_summary(state)["content"] == "Prior task completed"
    assert read_notepad(state)["content"] == "决定：使用 UTF-8"


def test_snapshot_retains_recent_context_and_is_detached(state):
    graph_state = {
        "runtime": state,
        "task": "Implement memory",
        "session_id": "session-1",
        "session_turn": 2,
        "plan_summary": "Implement then verify",
        "todos": [{"id": "1", "content": "Implement", "status": "pending", "note": ""}],
        "acceptance_criteria": ["Memory is bounded"],
        "verification_commands": ["pytest"],
        "sources": [{"title": "Docs", "url": "https://example.org", "content": "large body"}],
        "agent_handoffs": [{"instruction": str(index)} for index in range(9)],
        "compression_events": [{"summary": str(index)} for index in range(5)],
        "messages": ["Raw transcript must stay outside the memory snapshot"],
        "attempts": 1,
        "max_attempts": 5,
    }
    original = deepcopy(graph_state)
    memory = build_layered_memory(graph_state, node="codeAgent")
    working = memory["working_memory"]
    assert working["node"] == "codeAgent"
    for key in ("task", "session_id", "session_turn", "plan_summary", "attempts", "max_attempts"):
        assert working[key] == graph_state[key]
    assert working["sources"] == [{"title": "Docs", "url": "https://example.org"}]
    assert working["agent_handoffs"] == graph_state["agent_handoffs"][-6:]
    assert (
        memory["history_summary_store"]["compression_events"]
        == graph_state["compression_events"][-3:]
    )
    assert "Raw transcript" not in format_layered_memory_for_prompt(memory)
    working["todos"][0]["status"] = "completed"
    working["acceptance_criteria"].clear()
    working["verification_commands"].clear()
    working["sources"][0]["title"] = "Changed"
    working["agent_handoffs"][0]["instruction"] = "Changed"
    memory["history_summary_store"]["compression_events"][0]["summary"] = "Changed"
    memory["rules"]["rules"].clear()
    assert graph_state == original
    assert build_layered_memory(graph_state)["rules"]["rules"]


def test_all_text_budgets_are_applied(state):
    budgets = {
        "research_notes": 1600,
        "code_agent_summary": 1000,
        "verifier_summary": 1000,
        "last_error": 1400,
        "history_summary": 2200,
        "context_summary": 1600,
    }
    graph_state = {"runtime": state, **{key: "文" * 3000 for key in budgets}}
    (state.workspace / "NOTEPAD.md").write_text("文" * 3000, encoding="utf-8")
    memory = build_layered_memory(graph_state)
    text_fields = {**memory["working_memory"], **memory["history_summary_store"]}
    for key, limit in {**budgets, "notepad": 1800}.items():
        assert len(text_fields[key]) == limit
        assert text_fields[key].endswith("...")


def test_short_text_boundaries_and_handoff_isolation():
    assert _short_text("", 10) == ""
    assert _short_text("hello", 5) == "hello"
    assert _short_text("hello!", 5) == "he..."
    assert _short_text("hello", 0) == ""
    with pytest.raises(ValueError, match="limit"):
        _short_text("hello", -1)
    assert _trim_handoffs([]) == []
    handoffs = [{"instruction": "Implement"}]
    trimmed = _trim_handoffs(handoffs)
    trimmed[0]["instruction"] = "Changed"
    assert handoffs[0]["instruction"] == "Implement"


@pytest.mark.parametrize(
    "file_name,reader", [("NOTEPAD.md", read_notepad), ("HISTORY_SUMMARY.md", read_history_summary)]
)
def test_memory_readers_reject_hard_links(state, file_name, reader):
    outside = state.workspace.parent / "outside.md"
    outside.write_text("private", encoding="utf-8")
    (state.workspace / file_name).hardlink_to(outside)
    with pytest.raises(ToolException, match="Hard-linked"):
        reader(state)


def test_unreadable_history_is_reported(state):
    (state.workspace / "HISTORY_SUMMARY.md").write_bytes(b"\xff")
    with pytest.raises(ToolException, match="Cannot read HISTORY_SUMMARY.md"):
        read_history_summary(state)


@pytest.mark.parametrize("payload", [{}, {"task": '引用 "UTF-8" 与中文'}, {"todos": []}])
def test_formatted_memory_is_embedded_in_valid_task_json(state, payload):
    memory = build_layered_memory({"runtime": state})
    formatted = format_input_with_memory(payload, memory)
    assert format_layered_memory_for_prompt(memory) in formatted
    assert json.loads(formatted) == {**payload, "memory": memory}


def test_memory_event_is_detached_from_prompt_snapshot(state):
    memory = build_layered_memory({"runtime": state})
    event = memory_event(memory, node="planner")
    assert event == {"type": "memory", "node": "planner", "memory": memory}
    event["memory"]["rules"]["rules"].clear()
    assert memory["rules"]["rules"]
    with pytest.raises(ValueError, match="memory field"):
        format_input_with_memory({"memory": {}}, memory)
