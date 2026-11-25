import json

import pytest
from langchain_core.messages import AIMessage

from mokioclaw.graph import nodes
from mokioclaw.graph.workflow import build_entry_workflow


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.histories = []
        self.tools = []

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def invoke(self, messages):
        self.histories.append(list(messages))
        return next(self.responses)


def router_payload(route="chat", confidence=0.9, reason="Small talk"):
    return json.dumps({"route": route, "reason": reason, "confidence": confidence})


def use_model(monkeypatch, responses):
    model = FakeModel(responses)
    monkeypatch.setattr(nodes, "create_model", lambda: model)
    return model


def entry_inputs(state):
    return {
        "task": "你好",
        "runtime": state,
        "messages": [],
        "session_id": "session-1",
        "session_turn": 1,
    }


def test_build_entry_workflow_needs_no_model_or_credentials(monkeypatch):
    def fail():
        raise AssertionError("Building a graph must not call a model")

    monkeypatch.setattr(nodes, "create_model", fail)
    assert callable(build_entry_workflow().invoke)


@pytest.mark.parametrize(
    "content",
    [
        "not JSON",
        "{}",
        json.dumps({"route": "other"}),
        json.dumps({"route": "chat", "confidence": 0.3}),
        json.dumps({"route": "workflow", "confidence": 0.1}),
    ],
)
def test_intent_router_defaults_to_workflow_on_invalid_or_low_confidence(
    state, monkeypatch, content
):
    model = use_model(monkeypatch, [AIMessage(content=content)])
    result = nodes.intent_router_node(entry_inputs(state))
    assert result["intent_route"] == "workflow"
    payload = json.loads(model.histories[0][1].content)
    assert payload["input"] == "你好"
    assert payload["session_context"].startswith("session_id:")
    assert "turn_index" in payload["session_context"]


def test_intent_router_accepts_confident_chat(state, monkeypatch):
    model = use_model(monkeypatch, [AIMessage(content=router_payload())])
    result = nodes.intent_router_node(entry_inputs(state))
    assert result["intent_route"] == "chat"
    assert result["intent_reason"] == "Small talk"
    assert result["intent_confidence"] == 0.9
    assert "You are the intent router" in model.histories[0][0].content


def test_chat_route_answers_without_tools_and_records_exchange(state, monkeypatch):
    model = use_model(
        monkeypatch,
        [
            AIMessage(content=router_payload()),
            AIMessage(content="你好！有什么可以帮你？"),
        ],
    )
    result = build_entry_workflow().invoke(entry_inputs(state))
    assert result["intent_route"] == "chat"
    assert result["chat_response"] == "你好！有什么可以帮你？"
    assert result["final_answer"] == "你好！有什么可以帮你？"
    assert [message.content for message in result["messages"]] == [
        "你好",
        "你好！有什么可以帮你？",
    ]
    assert "lightweight chat node" in model.histories[1][0].content
    assert model.tools == []


def test_workflow_route_ends_for_main_workflow_handoff(state, monkeypatch):
    use_model(monkeypatch, [AIMessage(content=router_payload("workflow", 0.95))])
    result = build_entry_workflow().invoke(entry_inputs(state))
    assert result["intent_route"] == "workflow"
    assert not result.get("final_answer")
    assert not result.get("chat_response")


def test_intent_route_fn():
    assert nodes.intent_route_fn({"intent_route": "chat"}) == "chat_responder"
    assert nodes.intent_route_fn({"intent_route": "workflow"}) == "planner"
    assert nodes.intent_route_fn({}) == "planner"
    assert nodes.intent_route_fn({"intent_route": "chat", "extra": True}) == "chat_responder"
