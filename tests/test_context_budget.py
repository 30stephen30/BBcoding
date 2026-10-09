import json
from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from mokioclaw.agents import code_agent
from mokioclaw.graph import nodes
from mokioclaw.graph.context import bounded_transcript, estimate_tokens, fit_messages


class BudgetModel:
    def __init__(self, responses=(), limit=12000):
        self.responses = iter(responses)
        self.limit = limit
        self.histories = []

    def bind_tools(self, tools):
        return self

    def get_num_tokens_from_messages(self, messages):
        return sum(len(message.model_dump_json().encode("utf-8")) for message in messages)

    def invoke(self, messages):
        assert self.get_num_tokens_from_messages(messages) <= self.limit * 4 // 5
        self.histories.append(deepcopy(messages))
        return next(self.responses)


def test_budget_trims_old_exchanges_as_complete_tool_groups():
    model = BudgetModel()
    old = AIMessage(
        content="",
        tool_calls=[{"name": "FileReadTool", "args": {}, "id": "old", "type": "tool_call"}],
    )
    latest = AIMessage(
        content="",
        tool_calls=[{"name": "FileReadTool", "args": {}, "id": "latest", "type": "tool_call"}],
    )
    messages = [
        SystemMessage(content="Keep rules"),
        HumanMessage(content="Keep task"),
        old,
        ToolMessage(content="x" * 50000, tool_call_id="old"),
        latest,
        ToolMessage(content="Recent result", tool_call_id="latest"),
    ]
    original = deepcopy(messages)
    fitted = fit_messages(model, messages, token_limit=12000)
    assert fitted == [messages[0], messages[1], latest, messages[-1]]
    assert messages == original


def test_structured_input_stays_valid_json_when_bounded():
    model = BudgetModel()
    payload = {"task": "Finish task", "records": [{"stdout": "中文" * 10000} for _ in range(12)]}
    messages = [
        SystemMessage(content="Keep rules"),
        HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
    ]
    fitted = fit_messages(model, messages, token_limit=12000)
    parsed = json.loads(fitted[1].content)
    assert parsed["task"] == "Finish task"
    assert len(parsed["records"]) == 12
    assert all("context truncated" in record["stdout"] for record in parsed["records"])
    assert model.get_num_tokens_from_messages(fitted) <= 9600


def test_fallback_does_not_underestimate_chinese_or_escape_heavy_text():
    messages = [HumanMessage(content="中文" * 1000 + '\\"' * 1000)]
    assert estimate_tokens(None, messages) >= len(messages[0].content.encode("utf-8"))


def test_unshrinkable_request_is_rejected_before_invoke():
    model = BudgetModel()
    messages = [SystemMessage(content="x" * 20000), HumanMessage(content="Task")]
    with pytest.raises(ValueError, match="cannot fit context_token_limit"):
        fit_messages(model, messages, token_limit=12000)
    assert model.histories == []


def test_repeated_specialist_delegation_does_not_nest_history(state, monkeypatch):
    class Model(BudgetModel):
        def invoke(self, messages):
            self.histories.append(deepcopy(messages))
            return AIMessage(content="Done")

    model = Model()
    monkeypatch.setattr(code_agent, "create_model", lambda: model)
    graph_state = {"runtime": state, "task": "Finish", "messages": []}
    for _ in range(15):
        result = code_agent.run_code_agent(graph_state, "Implement")
        graph_state["messages"].extend(result["messages"])
    inputs = [history[1].content for history in model.histories]
    assert max(map(len, inputs)) == min(map(len, inputs))
    assert all("recent_messages" not in json.loads(content) for content in inputs)


def test_code_loop_bounds_large_tool_result_before_next_request(state, monkeypatch):
    (state.workspace / "large.txt").write_text("x" * 100000, encoding="utf-8")
    action = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "FileReadTool",
                "args": {"file_path": "large.txt"},
                "id": "read",
                "type": "tool_call",
            }
        ],
    )
    model = BudgetModel([action, AIMessage(content="Verified")])
    monkeypatch.setattr(code_agent, "create_model", lambda: model)
    result = code_agent.run_code_agent(
        {"runtime": state, "task": "Read file", "context_token_limit": 12000}, "Inspect file"
    )
    assert result["summary"] == "Verified"
    observation = model.histories[1][-1]
    assert isinstance(observation, ToolMessage) and observation.tool_call_id == "read"
    assert "context truncated" in observation.content


def test_planner_loop_bounds_large_tool_results_before_next_request():
    from langchain_core.tools import StructuredTool

    def read() -> str:
        """Return a large observation."""
        return "x" * 100000

    model = BudgetModel(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "read", "args": {}, "id": "read", "type": "tool_call"}],
            ),
            AIMessage(content="Done"),
        ]
    )
    messages = [SystemMessage(content="Rules"), HumanMessage(content="Task")]
    events = list(
        nodes._react_events(
            model, [StructuredTool.from_function(read)], messages, token_limit=12000
        )
    )
    assert events[-1]["summary"] == "Done"
    assert "context truncated" in model.histories[1][-1].content


def test_compressor_can_summarize_an_oversized_legacy_transcript(state, monkeypatch):
    report = {
        "summary": "Resume safely",
        "active_goal": "Finish task",
        "completed_work": [],
        "open_todos": [],
        "important_files": [],
        "tool_findings": [],
        "sources": [],
        "next_steps": [],
        "risks": [],
    }
    model = BudgetModel([AIMessage(content=json.dumps(report))])
    monkeypatch.setattr(nodes, "create_model", lambda: model)
    nested = HumanMessage(
        content=json.dumps(
            {
                "task": "Finish task",
                "instruction": "Continue",
                "memory": {},
                "recent_messages": [{"content": "old transcript" * 200000}],
            }
        )
    )
    history = [nested, ToolMessage(content="stdout" * 100000, tool_call_id="old")]
    records = bounded_transcript(history)
    assert "recent_messages" not in records[0]["content"]
    assert len(records[1]["content"]) <= 4000
    result = nodes.context_compressor_node(
        {
            "runtime": state,
            "task": "Finish task",
            "messages": history,
            "context_token_limit": 12000,
            "context_token_count": 2100252,
        }
    )
    assert result["context_should_compress"] is False
    assert result["compression_events"][-1]["tokens_before"] == 2100252
    assert "Resume safely" in result["history_summary"]
    assert model.get_num_tokens_from_messages(model.histories[0]) <= 9600
