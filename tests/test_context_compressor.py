import json
from copy import deepcopy
from unittest.mock import Mock

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import ToolException
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages

from mokioclaw.graph import nodes
from mokioclaw.graph.context import estimate_tokens
from mokioclaw.graph.state import MokioGraphState
from mokioclaw.prompts.stage4 import CONTEXT_COMPRESSION_PROMPT


def compression_report():
    return {
        "summary": "继续实现；基础文件已创建。",
        "active_goal": "Finish a greeting",
        "completed_work": ["Created hello.txt"],
        "open_todos": ["Verify greeting"],
        "important_files": ["hello.txt"],
        "tool_findings": ["Greeting is currently hello"],
        "sources": [{"title": "Docs", "url": "https://example.org/docs"}],
        "next_steps": ["Run the checks"],
        "risks": ["Tests still need review"],
    }


@pytest.fixture
def compression_state(state):
    return {
        "runtime": state,
        "task": "Finish a greeting",
        "messages": [
            HumanMessage(content="Create a greeting", id="task"),
            AIMessage(
                content="",
                id="action",
                tool_calls=[
                    {
                        "name": "FileWriteTool",
                        "args": {"file_path": "hello.txt", "content": "hello"},
                        "id": "write",
                        "type": "tool_call",
                    }
                ],
            ),
            ToolMessage(content="File written", tool_call_id="write", id="observation"),
        ],
        "plan_summary": "Write then verify",
        "todos": [{"id": "verify", "content": "Verify", "status": "pending", "note": ""}],
        "acceptance_criteria": ["Greeting matches the task"],
        "verification_commands": ["pytest"],
        "verification_results": [
            {
                "command": "pytest",
                "ok": False,
                "exit_code": 1,
                "stdout": "x" * 6000,
                "stderr": "y" * 6000,
            }
        ],
        "verification_checks": [{"name": "Greeting", "passed": False, "detail": "x" * 6000}],
        "recommended_next_instruction": "Fix failed test",
        "last_error": "Missing expected greeting",
        "research_notes": "x" * 6000,
        "sources": [{"title": "Docs", "url": "https://example.org/docs", "content": "x" * 6000}],
        "agent_handoffs": [
            {
                "from_agent": "planner",
                "to_agent": "codeAgent",
                "instruction": str(index),
                "result": "x" * 6000,
            }
            for index in range(8)
        ],
        "compression_events": [{"node": "context_compressor", "summary": "Old compression"}],
        "context_token_count": 450000,
        "context_should_compress": True,
        "context_next_node": "planner",
        "attempts": 1,
        "max_attempts": 3,
    }


def use_model(monkeypatch, *, payload=None, text=None):
    model = Mock()
    model.invoke.return_value = AIMessage(
        content=text if text is not None else json.dumps(payload or compression_report())
    )
    model.get_num_tokens_from_messages.return_value = 1234
    monkeypatch.setattr(nodes, "create_model", lambda: model)
    return model


def test_compressor_preserves_report_and_replaces_transcript(compression_state, monkeypatch):
    model = use_model(monkeypatch)
    original = deepcopy(compression_state)
    result = nodes.context_compressor_node(compression_state)
    sent = model.invoke.call_args.args[0]
    assert isinstance(sent[0], SystemMessage)
    assert sent[0].content == CONTEXT_COMPRESSION_PROMPT
    assert isinstance(sent[1], HumanMessage)
    payload = json.loads(sent[1].content)
    assert len(payload["messages"]) == 3
    assert payload["messages"][1]["tool_calls"][0]["args"]["content"] == "hello"
    assert payload["messages"][2]["tool_call_id"] == "write"
    assert payload["memory"]["working_memory"]["todos"] == compression_state["todos"]
    assert payload["verification_results"][0]["exit_code"] == 1
    assert payload["recommended_next_instruction"] == "Fix failed test"
    assert isinstance(result["messages"][0], RemoveMessage)
    assert result["messages"][0].id == REMOVE_ALL_MESSAGES
    merged = add_messages(compression_state["messages"], result["messages"])
    assert len(merged) == 1 and isinstance(merged[0], AIMessage)
    summary = merged[0].content
    assert summary == result["context_summary"] == result["history_summary"]
    for key, value in compression_report().items():
        if isinstance(value, str):
            assert value in summary
        else:
            assert json.dumps(value, ensure_ascii=False) in summary
        if key != "summary":
            assert f"{key}:" in summary
    history_path = compression_state["runtime"].workspace / "HISTORY_SUMMARY.md"
    assert history_path.read_text(encoding="utf-8") == summary
    assert result["context_should_compress"] is False
    assert result["context_token_count"] == 1234
    assert result["context_next_node"] == "planner"
    counted = model.get_num_tokens_from_messages.call_args.args[0]
    assert counted[0] == merged[0]
    assert len(counted) == 2  # Old transcript is excluded from the new estimate.
    assert json.loads(counted[1].content)["history_summary_store"]["history_exists"]
    event = result["compression_events"][-1]
    assert event["tokens_before"] == 450000 and event["tokens_after"] == 1234
    assert result["compression_events"][:-1] == original["compression_events"]
    assert len(event["summary"]) <= 1600
    assert len(result["research_notes"]) == 1600
    assert len(result["agent_handoffs"]) == 6
    assert result["agent_handoffs"][0]["instruction"] == "2"
    assert all(len(handoff["result"]) == 1000 for handoff in result["agent_handoffs"])
    assert result["sources"] == [{"title": "Docs", "url": "https://example.org/docs"}]
    assert len(result["verification_results"][0]["stdout"]) == 1200
    assert len(result["verification_results"][0]["stderr"]) == 1200
    assert result["verification_results"][0]["exit_code"] == 1
    assert len(result["verification_checks"][0]["detail"]) == 1000
    assert result["memory_snapshot"]["history_summary_store"]["compression_events"][-1] == event
    assert compression_state == original
    result["compression_events"][0]["summary"] = "Changed"
    assert compression_state == original


def test_compressor_with_real_graph_reducer(compression_state, monkeypatch):
    use_model(monkeypatch)
    graph = StateGraph(MokioGraphState)
    graph.add_node("context_compressor", nodes.context_compressor_node)
    graph.add_edge(START, "context_compressor")
    graph.add_edge("context_compressor", END)
    result = graph.compile().invoke(compression_state)
    assert len(result["messages"]) == 1
    assert result["messages"][0].content == result["context_summary"]
    for key in ("task", "todos", "acceptance_criteria", "verification_commands", "attempts"):
        assert result[key] == compression_state[key]


def test_tokenizer_failure_falls_back_after_compression(state, monkeypatch):
    model = use_model(monkeypatch)
    model.get_num_tokens_from_messages.side_effect = NotImplementedError("No tokenizer")
    result = nodes.context_compressor_node({"runtime": state})
    counted = model.get_num_tokens_from_messages.call_args.args[0]
    assert result["context_token_count"] == estimate_tokens(None, counted)
    assert result["context_token_count"] > 0
    assert result["context_next_node"] == "verifier"
    assert result["context_should_compress"] is False


@pytest.mark.parametrize(
    "text",
    [
        "not JSON",
        "[]",
        "{}",
        json.dumps({**compression_report(), "summary": " "}),
        json.dumps({**compression_report(), "summary": 123}),
        json.dumps({**compression_report(), "risks": None}),
    ],
)
def test_invalid_report_preserves_history(compression_state, monkeypatch, text):
    use_model(monkeypatch, text=text)
    original = deepcopy(compression_state)
    path = compression_state["runtime"].workspace / "HISTORY_SUMMARY.md"
    path.write_text("Prior summary", encoding="utf-8")
    with pytest.raises(ValueError):
        nodes.context_compressor_node(compression_state)
    assert path.read_text(encoding="utf-8") == "Prior summary"
    assert compression_state == original


def test_model_failure_does_not_write_or_clear_history(compression_state, monkeypatch):
    model = use_model(monkeypatch)
    model.invoke.side_effect = RuntimeError("Provider unavailable")
    original = deepcopy(compression_state)
    with pytest.raises(RuntimeError, match="Provider unavailable"):
        nodes.context_compressor_node(compression_state)
    assert compression_state == original
    assert not (compression_state["runtime"].workspace / "HISTORY_SUMMARY.md").exists()


def test_persistence_failure_does_not_clear_transcript(compression_state, monkeypatch):
    use_model(monkeypatch)
    original = deepcopy(compression_state)

    def fail(self, file_path, content):
        raise ToolException("Disk unavailable")

    monkeypatch.setattr(nodes.FileWriteTool, "run", fail)
    with pytest.raises(ToolException, match="Disk unavailable"):
        nodes.context_compressor_node(compression_state)
    assert compression_state == original


def test_oversized_report_is_bounded_and_accepts_fenced_json(state, monkeypatch):
    payload = {key: "文" * 20000 for key in compression_report()}
    use_model(monkeypatch, text=f"```json\n{json.dumps(payload)}\n```")
    result = nodes.context_compressor_node({"runtime": state, "code_agent_summary": "x" * 6000})
    assert len(result["context_summary"]) < 11000
    assert result["context_summary"].count("...") == 9
    assert len(result["code_agent_summary"]) == 1000
