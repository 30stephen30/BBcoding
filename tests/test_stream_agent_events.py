import json
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from mokioclaw.core import agent
from mokioclaw.core.approval import ApprovalDecision
from mokioclaw.core.checkpoint import CheckpointManager
from mokioclaw.core.state import create_runtime
from mokioclaw.tools.bash_tool import BashTool
from mokioclaw.tools.registry import build_tools


def overview(workspace):
    paths = list((workspace / ".mokioclaw" / "traces").glob("*/trace.json"))
    assert len(paths) == 1
    return json.loads(paths[0].read_text(encoding="utf-8"))


def test_create_runtime_normalizes_modes_and_passes_callback(state):
    def handler(request):
        return ApprovalDecision(False, "declined")

    runtime = create_runtime(
        state.workspace, approval_mode=" DENY ", approval_handler=handler,
        checkpoint_mode=" STRICT ", trace_mode=" ON ",
    )
    assert runtime.approval_mode == "deny"
    assert runtime.approval_handler is handler
    assert runtime.checkpoint_mode == "strict"
    assert runtime.trace_mode == "on"
    assert runtime.resume_from is None


def test_bash_and_registry_inherit_runtime_approval(state, monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return ApprovalDecision(False, "human declined")

    runtime = replace(state, approval_handler=handler)
    monkeypatch.setattr("subprocess.Popen", lambda *args, **kwargs: pytest.fail("Must not execute"))
    direct = BashTool(runtime).run("uv sync")
    bound = next(tool for tool in build_tools(runtime) if tool.name == "BashTool")
    registered = bound.invoke({"command": "uv add example"})
    assert direct["ok"] is registered["ok"] is False
    assert len(requests) == 2
    assert direct["approval_reason"] == "human declined"
    assert BashTool(replace(runtime, approval_mode="deny")).run("uv sync")["ok"] is False
    assert len(requests) == 2


@pytest.mark.parametrize("mode", ["light", "strict"])
def test_stream_records_raw_events_merges_messages_and_finalizes(state, monkeypatch, mode):
    saves = []
    original_save = CheckpointManager.save

    def save(self, current_state, **kwargs):
        saves.append((kwargs["status"], kwargs["latest_node"]))
        return original_save(self, current_state, **kwargs)

    monkeypatch.setattr(CheckpointManager, "save", save)
    response = AIMessage(content="Plan", id="ai-1")
    result = ToolMessage(content='{"ok": false, "requires_approval": true}',
                         tool_call_id="tool-1", id="tool-message-1")
    emitted = [
        ("custom", {"type": "model_response", "node": "planner", "message": response}),
        ("custom", {"type": "tool_call", "node": "planner", "tool": "BashTool"}),
        ("custom", {"type": "tool_result", "node": "planner", "message": result}),
        ("updates", {"planner": {"messages": [response, result], "plan_summary": "Saved plan"}}),
        ("updates", {"verifier": {"attempts": 1, "passed": True}}),
        ("updates", {"final": {"final_answer": "done"}}),
    ]

    class Workflow:
        def stream(self, inputs, **kwargs):
            assert kwargs["stream_mode"] == ["updates", "custom"]
            assert inputs["runtime"].checkpoint_mode == mode
            yield from emitted

    monkeypatch.setattr(agent, "build_workflow", Workflow)
    events = list(agent.stream_agent_events(
        "Task", workspace=state.workspace, checkpoint_mode=mode,
    ))
    assert [event["type"] for event in events] == [
        "custom_event", "custom_event", "custom_event", "graph_event", "graph_event", "graph_event"
    ]
    assert all(event["event"] is raw for event, (_, raw) in zip(events, emitted, strict=True))
    assert saves[0] == ("started", "start")
    assert saves[-1] == ("finished", "final")
    trace = overview(state.workspace)
    assert trace["status"] == "finished"
    assert trace["tool_calls"] == trace["failed_tool_calls"] == trace["approval_count"] == 1
    assert trace["node_visits"] == {"planner": 1, "verifier": 1, "final": 1}
    assert trace["checkpoint_count"] == (8 if mode == "strict" else 6)
    manager = CheckpointManager(state)
    payload = json.loads((manager.root / "checkpoint.json").read_text(encoding="utf-8"))
    assert payload["status"] == "finished"
    assert payload["state_summary"]["attempts"] == 1
    assert payload["state_summary"]["final_answer"] == "done"
    if mode == "strict":
        assert len(payload["state"]["messages"]) == 2
        assert len((manager.root / "events.jsonl").read_text(encoding="utf-8").splitlines()) == 6


def test_keyboard_interrupt_saves_state_and_resume_restores_files(state, monkeypatch):
    captured = {}

    class InterruptedWorkflow:
        def stream(self, inputs, **kwargs):
            (inputs["runtime"].workspace / "sample.txt").write_text("captured")
            yield "updates", {"planner": {"plan_summary": "Work in progress", "attempts": 1}}
            raise KeyboardInterrupt

    monkeypatch.setattr(agent, "build_workflow", InterruptedWorkflow)
    with pytest.raises(KeyboardInterrupt):
        list(agent.stream_agent_events("Original task", workspace=state.workspace))
    manager = CheckpointManager(state)
    payload = json.loads((manager.root / "checkpoint.json").read_text())
    assert payload["status"] == "interrupted"
    assert payload["latest_node"] == "planner"
    assert payload["state_summary"]["plan_summary"] == "Work in progress"
    assert overview(state.workspace)["status"] == "interrupted"
    (state.workspace / "sample.txt").write_text("changed after interruption")

    class ResumedWorkflow:
        def stream(self, inputs, **kwargs):
            captured.update(inputs)
            assert (inputs["runtime"].workspace / "sample.txt").read_text() == "captured"
            yield "updates", {"final": {"final_answer": "resumed"}}

    monkeypatch.setattr(agent, "build_workflow", ResumedWorkflow)
    events = list(agent.stream_agent_events(
        "", workspace=state.workspace.parent / "unused", resume_workspace=state.workspace,
    ))
    assert events[-1]["event"]["final"]["final_answer"] == "resumed"
    assert captured["task"] == "Original task"
    assert captured["attempts"] == 1
    assert captured["runtime"].workspace == state.workspace
    traces = list((state.workspace / ".mokioclaw" / "traces").glob("*/events.jsonl"))
    assert len(traces) == 2
    starts = [json.loads(path.read_text(encoding="utf-8").splitlines()[0]) for path in traces]
    assert any(event["data"]["resumed"] and event["data"]["resume_event"] for event in starts)


def test_custom_tool_result_checkpoint_captures_files_before_node_update(state, monkeypatch):
    class Workflow:
        def stream(self, inputs, **kwargs):
            (inputs["runtime"].workspace / "sample").write_text("tool output")
            yield "custom", {"type": "tool_result", "node": "codeAgent", "ok": True}
            raise KeyboardInterrupt

    monkeypatch.setattr(agent, "build_workflow", Workflow)
    stream = agent.stream_agent_events("Task", workspace=state.workspace)
    assert next(stream)["type"] == "custom_event"
    manager = CheckpointManager(state)
    payload = json.loads((manager.root / "checkpoint.json").read_text())
    assert payload["status"] == "running"
    assert payload["latest_node"] == "codeAgent"
    assert payload["workspace_manifest"][0]["path"] == "sample"
    stream.close()
    assert overview(state.workspace)["status"] == "interrupted"


def test_stream_failure_finalizes_failed_checkpoint_and_trace(state, monkeypatch):
    class Workflow:
        def stream(self, inputs, **kwargs):
            yield "updates", {"planner": {"plan_summary": "Keep this"}}
            raise ValueError("Test failure")

    monkeypatch.setattr(agent, "build_workflow", Workflow)
    with pytest.raises(ValueError, match="Test failure"):
        list(agent.stream_agent_events("Task", workspace=state.workspace))
    payload = json.loads((CheckpointManager(state).root / "checkpoint.json").read_text())
    assert payload["status"] == "failed"
    assert payload["state_summary"]["plan_summary"] == "Keep this"
    assert overview(state.workspace)["status"] == "failed"


def test_keyboard_interrupt_is_preserved_if_final_save_fails(state, monkeypatch):
    original_save = CheckpointManager.save

    def save(self, current_state, **kwargs):
        if kwargs["status"] == "interrupted":
            raise OSError("Cannot save final checkpoint")
        return original_save(self, current_state, **kwargs)

    class Workflow:
        def stream(self, inputs, **kwargs):
            yield "updates", {"planner": {"plan_summary": "Recoverable plan"}}
            raise KeyboardInterrupt

    monkeypatch.setattr(CheckpointManager, "save", save)
    monkeypatch.setattr(agent, "build_workflow", Workflow)
    with pytest.raises(KeyboardInterrupt) as error:
        list(agent.stream_agent_events("Task", workspace=state.workspace))
    assert "Cannot save final checkpoint" in error.value.__notes__[0]
    assert overview(state.workspace)["status"] == "interrupted"


def test_disabled_persistence_creates_no_metadata(state, monkeypatch):
    class Workflow:
        def stream(self, inputs, **kwargs):
            yield "updates", {"final": {"final_answer": "done"}}

    monkeypatch.setattr(agent, "build_workflow", Workflow)
    events = list(agent.stream_agent_events(
        "Task", workspace=state.workspace, checkpoint_mode="off", trace_mode="off",
    ))
    assert len(events) == 1
    assert not (state.workspace / ".mokioclaw").exists()


def test_stream_approval_policy_reaches_registered_tools(state, monkeypatch):
    class Workflow:
        def stream(self, inputs, **kwargs):
            runtime = inputs["runtime"]
            tool = next(tool for tool in build_tools(runtime) if tool.name == "BashTool")
            result = tool.invoke({"command": "pip install example"})
            assert result["ok"] is False
            assert runtime.approval_mode == "deny"
            yield "custom", {"type": "tool_result", "node": "codeAgent", "result": result}
            yield "updates", {"final": {"final_answer": "denied"}}

    monkeypatch.setattr(agent, "build_workflow", Workflow)
    list(agent.stream_agent_events(
        "Task", workspace=state.workspace, approval_mode="deny", checkpoint_mode="off",
    ))
    trace = overview(state.workspace)
    assert trace["failed_tool_calls"] == trace["approval_count"] == 1


@pytest.mark.parametrize("kwargs", [{"max_attempts": 0}, {"task": " "}])
def test_stream_validates_before_creating_metadata(state, kwargs):
    task = kwargs.pop("task", "Task")
    with pytest.raises(ValueError):
        list(agent.stream_agent_events(task, workspace=state.workspace, **kwargs))
    assert not (state.workspace / ".mokioclaw").exists()


@pytest.mark.parametrize("event,expected", [
    ({"event": "tool_result"}, True), ({"type": "handoff"}, True),
    ({"type": "model_start"}, False), ({"type": "model_response"}, False),
])
def test_custom_event_checkpoint_selection(event, expected):
    assert agent._custom_event_needs_checkpoint(event) is expected
