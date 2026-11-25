import json

import pytest

from mokioclaw.core import agent


class FakeGraph:
    def __init__(self, events):
        self.events = events
        self.inputs = None

    def stream(self, inputs, **kwargs):
        self.inputs = dict(inputs)
        assert kwargs["stream_mode"] == ["updates", "custom"]
        yield from self.events


def chat_graph(answer, *, storage=None):
    graph = FakeGraph(
        [
            (
                "updates",
                {
                    "intent_router": {
                        "intent_route": "chat",
                        "intent_reason": "greeting",
                        "intent_confidence": 0.9,
                    }
                },
            ),
            ("updates", {"chat_responder": {"chat_response": answer, "final_answer": answer}}),
        ]
    )
    if storage is not None:
        storage["graph"] = graph
    return graph


def workflow_graph(events=None, *, storage=None):
    graph = FakeGraph(
        events
        or [
            (
                "updates",
                {
                    "intent_router": {
                        "intent_route": "workflow",
                        "intent_reason": "task",
                        "intent_confidence": 0.9,
                    }
                },
            )
        ]
    )
    if storage is not None:
        storage["graph"] = graph
    return graph


def session_payload(workspace):
    path = workspace / ".mokioclaw" / "session" / "session.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_chat_route_records_both_session_turns(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "build_entry_workflow", lambda: chat_graph("你好！"))
    events = list(
        agent.stream_session_events(
            "你好", session_workspace=tmp_path, checkpoint_mode="off", trace_mode="off"
        )
    )
    assert [event["type"] for event in events] == [
        "session_event",
        "graph_event",
        "graph_event",
        "session_event",
    ]
    assert events[0]["event"]["type"] == "user_turn"
    assert events[0]["event"]["turn"] == 1
    assert events[-1]["event"] == {"type": "assistant_turn", "turn": 1, "route": "chat"}
    session = session_payload(tmp_path)
    assert session["turn_index"] == 1
    assert [turn["role"] for turn in session["recent_turns"]] == ["user", "assistant"]
    assert session["recent_turns"][0]["content"] == "你好"
    assert session["recent_turns"][-1]["route"] == "chat"
    assert session["recent_turns"][-1]["content"] == "你好！"
    summary = (tmp_path / ".mokioclaw" / "session" / "SESSION_SUMMARY.md").read_text(
        encoding="utf-8"
    )
    assert session["session_id"] in summary
    assert "[assistant/chat]" in summary


def test_workflow_route_runs_main_graph_and_records_turn(tmp_path, monkeypatch):
    stored = {}
    monkeypatch.setattr(agent, "build_entry_workflow", lambda: workflow_graph(storage=stored))
    main = FakeGraph(
        [
            ("updates", {"planner": {"plan_summary": "Plan ready", "todos": []}}),
            ("updates", {"final": {"final_answer": "Status: PASSED", "passed": True}}),
        ]
    )
    monkeypatch.setattr(agent, "build_complex_workflow", lambda: main)
    events = list(
        agent.stream_session_events(
            "创建文件", session_workspace=tmp_path, checkpoint_mode="off", trace_mode="off"
        )
    )
    assert [event["type"] for event in events] == [
        "session_event",
        "graph_event",
        "graph_event",
        "graph_event",
        "session_event",
    ]
    assert events[-1]["event"]["route"] == "workflow"
    session = session_payload(tmp_path)
    assert session["recent_turns"][-1]["route"] == "workflow"
    assert session["recent_turns"][-1]["content"] == "Status: PASSED"
    assert main.inputs["session_turn"] == 1
    assert main.inputs["task"] == "创建文件"


def test_workflow_inputs_carry_session_context(tmp_path, monkeypatch):
    stored = {}
    monkeypatch.setattr(agent, "build_entry_workflow", lambda: workflow_graph(storage=stored))
    monkeypatch.setattr(
        agent,
        "build_complex_workflow",
        lambda: FakeGraph([("updates", {"final": {"final_answer": "done", "passed": True}})]),
    )
    list(
        agent.stream_session_events(
            "继续之前的工作", session_workspace=tmp_path, checkpoint_mode="off", trace_mode="off"
        )
    )
    inputs = stored["graph"].inputs
    assert inputs["session_id"]
    assert inputs["session_turn"] == 1
    context = inputs["session_context"]
    assert context.startswith("session_id:")
    assert "turn_index: 1" in context
    assert "[user]" in context and "继续之前的工作" in context


def test_second_turn_sees_prior_conversation(tmp_path, monkeypatch):
    first = {}
    second = {}
    monkeypatch.setattr(agent, "build_entry_workflow", lambda: chat_graph("回答一", storage=first))
    list(
        agent.stream_session_events(
            "问题一", session_workspace=tmp_path, checkpoint_mode="off", trace_mode="off"
        )
    )
    monkeypatch.setattr(agent, "build_entry_workflow", lambda: chat_graph("回答二", storage=second))
    list(
        agent.stream_session_events(
            "问题二", session_workspace=tmp_path, checkpoint_mode="off", trace_mode="off"
        )
    )
    session = session_payload(tmp_path)
    assert session["turn_index"] == 2
    assert [turn["content"] for turn in session["recent_turns"] if turn["role"] == "user"] == [
        "问题一",
        "问题二",
    ]
    context = second["graph"].inputs["session_context"]
    assert "问题一" in context
    assert "回答一" in context


def test_default_workspace_uses_cwd_workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent, "build_entry_workflow", lambda: chat_graph("hi"))
    list(agent.stream_session_events("hi", checkpoint_mode="off", trace_mode="off"))
    assert (tmp_path / "workspace" / ".mokioclaw" / "session" / "session.json").is_file()


def test_empty_task_raises_before_any_metadata(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="empty"):
        list(agent.stream_session_events("   ", session_workspace=tmp_path))
    assert not (tmp_path / ".mokioclaw").exists()


def test_workflow_failure_records_no_assistant_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "build_entry_workflow", lambda: workflow_graph())

    class FailingGraph:
        def stream(self, inputs, **kwargs):
            yield "updates", {"planner": {"plan_summary": "partial"}}
            raise ValueError("boom")

    monkeypatch.setattr(agent, "build_complex_workflow", lambda: FailingGraph())
    with pytest.raises(ValueError, match="boom"):
        list(
            agent.stream_session_events(
                "task", session_workspace=tmp_path, checkpoint_mode="off", trace_mode="off"
            )
        )
    session = session_payload(tmp_path)
    assert session["turn_index"] == 1
    assert [turn["role"] for turn in session["recent_turns"]] == ["user"]


def test_workflow_route_when_router_silent_defaults_to_workflow(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "build_entry_workflow", lambda: FakeGraph([]))
    main = FakeGraph([("updates", {"final": {"final_answer": "done", "passed": True}})])
    monkeypatch.setattr(agent, "build_complex_workflow", lambda: main)
    events = list(
        agent.stream_session_events(
            "task", session_workspace=tmp_path, checkpoint_mode="off", trace_mode="off"
        )
    )
    assert events[-1]["event"]["route"] == "workflow"


def test_checkpoint_events_are_streamed_when_persistence_on(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "build_entry_workflow", lambda: chat_graph("你好！"))
    events = list(
        agent.stream_session_events(
            "你好", session_workspace=tmp_path, checkpoint_mode="light", trace_mode="off"
        )
    )
    checkpoints = [
        event["event"]
        for event in events
        if event["type"] == "custom_event" and event["event"].get("type") == "checkpoint_saved"
    ]
    assert checkpoints, "checkpoint_saved events should be streamed when persistence is on"
    assert all(event["data"]["status"] == "running" for event in checkpoints)
    assert all(event["data"]["path"] for event in checkpoints)
