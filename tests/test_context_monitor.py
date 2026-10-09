import json
from copy import deepcopy
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from mokioclaw.graph import nodes


@pytest.mark.parametrize(
    "token_count,limit,compress",
    [(400000, None, False), (400001, None, True), (10, 10, False), (11, 10, True), (1, 0, True)],
)
def test_monitor_counts_transcript_and_current_memory(
    state, monkeypatch, token_count, limit, compress
):
    (state.workspace / "NOTEPAD.md").write_text("Durable decision", encoding="utf-8")
    graph_state = {
        "runtime": state,
        "task": "Continue implementation",
        "messages": [HumanMessage(content="Previous instruction"), AIMessage(content="Result")],
        "context_next_node": "planner",
        "memory_snapshot": {"stale": "Must rebuild from current state"},
    }
    if limit is not None:
        graph_state["context_token_limit"] = limit
    original = deepcopy(graph_state)
    model = Mock()
    model.get_num_tokens_from_messages.return_value = token_count
    monkeypatch.setattr(nodes, "create_model", lambda: model)
    result = nodes.context_monitor_node(graph_state)
    counted = model.get_num_tokens_from_messages.call_args.args[0]
    assert counted[:-1] == graph_state["messages"]
    assert isinstance(counted[-1], SystemMessage)
    memory = json.loads(counted[-1].content)
    assert memory["working_memory"]["task"] == graph_state["task"]
    assert memory["history_summary_store"]["notepad"] == "Durable decision"
    assert result == {
        "context_token_count": token_count,
        "context_should_compress": compress,
        "context_next_node": "planner",
    }
    assert graph_state == original
    model.invoke.assert_not_called()


@pytest.mark.parametrize("failure", ["tokenizer", "model"])
def test_monitor_falls_back_and_counts_tool_arguments(state, monkeypatch, failure):
    model = Mock()
    model.get_num_tokens_from_messages.side_effect = NotImplementedError("Tokenizer unavailable")

    def create_model():
        if failure == "model":
            raise RuntimeError("Provider unavailable")
        return model

    monkeypatch.setattr(nodes, "create_model", create_model)
    graph_state = {"runtime": state}
    empty = nodes.context_monitor_node(graph_state)
    assert empty["context_token_count"] > 0  # Layered memory alone uses context.
    assert empty["context_next_node"] == "verifier"
    assert not empty["context_should_compress"]
    graph_state["messages"] = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "FileWriteTool",
                    "args": {"file_path": "large.txt", "content": "x" * 8000},
                    "id": "write",
                    "type": "tool_call",
                }
            ],
        )
    ]
    graph_state["context_token_limit"] = empty["context_token_count"]
    result = nodes.context_monitor_node(graph_state)
    assert result["context_token_count"] >= empty["context_token_count"] + 2000
    assert result["context_should_compress"]


@pytest.mark.parametrize(
    "graph_state,expected",
    [
        ({}, "verifier"),
        ({"context_next_node": "planner"}, "planner"),
        ({"context_next_node": "verifier", "context_should_compress": False}, "verifier"),
        ({"context_next_node": "planner", "context_should_compress": True}, "context_compressor"),
        ({"passed": False, "context_should_compress": True}, "context_compressor"),
        ({"passed": True, "context_should_compress": True}, "final"),
        ({"passed": True, "context_next_node": "planner"}, "final"),
    ],
)
def test_context_monitor_route(graph_state, expected):
    assert nodes.context_monitor_route(graph_state) == expected
