import json

import pytest
from langchain_core.messages import AIMessage

from mokioclaw.core import agent


class ActorModel:
    def __init__(self, responses):
        self.responses = iter(responses)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return next(self.responses)


def test_agent_streams_uniform_events_and_final_result(state, mock_workflow):
    response = AIMessage(content="Created greeting")
    response.additional_kwargs["reasoning_content"] = "private reasoning"
    mock_workflow(ActorModel([response]))
    events = list(agent.run_agent("Create greeting", state))
    assert events[0]["type"] == "start"
    assert all(set(event) == {"type", "node", "attempt", "step", "data"} for event in events)
    updates = [event for event in events if event["type"] == "node_update"]
    assert [event["node"] for event in updates] == [
        "planner",
        "context_monitor",
        "verifier",
        "context_monitor",
        "final",
    ]
    assert any(e["type"] == "handoff" and e["data"]["to"] == "codeAgent" for e in events)
    assert all(event["attempt"] == 1 for event in updates)
    assert updates[-1]["data"]["passed"] is True
    assert updates[-1]["data"]["attempts"] == 1
    memories = [event for event in events if event["type"] == "memory"]
    assert [event["node"] for event in memories] == ["planner", "codeAgent", "verifier"]
    for event in memories:
        assert event["data"]["memory"]["working_memory"]["node"] == event["node"]
    assert "Status: PASSED" in updates[-1]["data"]["final_answer"]
    assert "private reasoning" not in json.dumps(events)
    assert response.additional_kwargs["reasoning_content"] == "private reasoning"


def test_attempts_above_default_recursion_limit_finish(state, mock_workflow):
    mock_workflow(ActorModel([AIMessage(content="Not done")] * 9), passed=False)
    events = list(agent.run_agent("Task", state, max_attempts=9))
    verifications = [e for e in events if e["type"] == "node_update" and e["node"] == "verifier"]
    assert [event["attempt"] for event in verifications] == list(range(1, 10))
    final = events[-1]
    assert final["node"] == "final"
    assert final["attempt"] == 9
    assert final["data"]["passed"] is False
    assert "9/9" in final["data"]["final_answer"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_attempts": 0},
        {"max_loops": 0},
        {"max_attempts": -1},
        {"context_token_limit": 0},
    ],
)
def test_agent_rejects_invalid_limits_before_building(state, monkeypatch, kwargs):
    monkeypatch.setattr(agent, "build_workflow", lambda: pytest.fail("Graph should not be built"))
    with pytest.raises(ValueError):
        list(agent.run_agent("Task", state, **kwargs))


def test_agent_passes_inputs_and_stream_modes(state, monkeypatch):
    captured = {}

    class Workflow:
        def stream(self, inputs, **kwargs):
            captured.update(inputs=inputs, **kwargs)
            yield "updates", {"verifier": {"passed": True, "attempts": 1}}
            yield "updates", {"final": {"final_answer": "done"}}

    monkeypatch.setattr(agent, "build_workflow", Workflow)
    events = list(
        agent.run_agent("Task", state, max_attempts=4, max_loops=6, context_token_limit=128000)
    )
    assert captured["stream_mode"] == ["updates", "custom"]
    assert captured["inputs"]["runtime"] is state
    assert captured["inputs"]["max_attempts"] == 4
    assert captured["inputs"]["max_loops"] == 6
    assert captured["inputs"]["context_token_limit"] == 128000
    assert captured["config"]["recursion_limit"] > 6 * 4 + 1
    assert events[-1]["data"]["final_answer"] == "done"


@pytest.mark.parametrize("interrupt", [False, True])
def test_agent_reports_missing_final_and_interruptions(state, monkeypatch, interrupt):
    class Workflow:
        def stream(self, inputs, **kwargs):
            if interrupt:
                yield "updates", {"__interrupt__": ()}

    monkeypatch.setattr(agent, "build_workflow", Workflow)
    stream = agent.run_agent("Task", state)
    assert next(stream)["type"] == "start"
    error = next(stream)
    assert error["type"] == "error"
    assert "final answer" in error["data"]["error"]
    with pytest.raises(RuntimeError):
        next(stream)


def test_agent_emits_error_then_propagates_model_failure(state, monkeypatch):
    from mokioclaw.graph import nodes

    class FailingActor(ActorModel):
        def invoke(self, messages):
            raise RuntimeError("Model unavailable")

    monkeypatch.setattr(nodes, "create_model", lambda: FailingActor([]))
    events = []
    with pytest.raises(RuntimeError, match="Model unavailable"):
        for event in agent.run_agent("Task", state):
            events.append(event)
    assert events[-1]["type"] == "error"
    assert events[-1]["node"] == "planner"
    assert "Model unavailable" in events[-1]["data"]["error"]
