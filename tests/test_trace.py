import importlib
import json
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from typer.testing import CliRunner

from mokioclaw.core import agent
from mokioclaw.core.checkpoint import CheckpointManager, workspace_manifest
from mokioclaw.core.trace import TraceRecorder, normalize_trace_mode


@pytest.fixture
def traced_state(state):
    return replace(state, trace_mode="on", trace_id="test-trace")


def read_events(recorder):
    return [json.loads(line) for line in
            (recorder.root / "events.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize(
    "mode,expected", [(None, "on"), ("bad", "on"), (" ON ", "on"), ("off", "off")]
)
def test_normalize_trace_mode(mode, expected):
    assert normalize_trace_mode(mode) == expected


def test_off_creates_no_files_and_returns_none(state):
    recorder = TraceRecorder(state, "Task")
    recorder.start({"runtime": state})
    recorder.record_custom_event({"type": "tool_call"})
    recorder.record_graph_update({"node": "planner"})
    assert recorder.end(status="completed", latest_node="final", final_state={}) is None
    assert not recorder.root.exists()


def test_trace_records_events_counters_and_overview(traced_state, monkeypatch):
    recorder = TraceRecorder(traced_state, "任务")
    ticks = iter([10.0, 10.125])
    monkeypatch.setattr("mokioclaw.core.trace.time.perf_counter", lambda: next(ticks))
    recorder.start({"task": "任务", "runtime": traced_state, "attempts": 0})
    recorder.record_custom_event({"type": "tool_call", "node": "codeAgent", "tool": "BashTool"})
    recorder.record_custom_event({"type": "tool_result", "node": "codeAgent", "result": {
        "ok": False, "requires_approval": True,
    }})
    recorder.record_custom_event({"type": "tool_start", "node": "codeAgent", "data": {
        "tool_call": {"name": "FileReadTool"},
    }})
    recorder.record_custom_event({"type": "tool_result", "data": {"result": {"ok": True}}})
    recorder.record_custom_event({"type": "checkpoint_saved", "data": {"status": "running"}})
    recorder.record_custom_event({"type": "handoff", "data": {
        "from": "planner", "to": "codeAgent",
    }})
    for node in ["planner", "verifier", "planner"]:
        recorder.record_graph_update({"type": "node_update", "node": node, "data": {}})
    overview = recorder.end(status="completed", latest_node="final", final_state={"passed": True})
    assert overview["trace_id"] == "test-trace"
    assert overview["task"] == "任务"
    assert overview["status"] == "completed"
    assert overview["duration_ms"] == 125
    assert overview["node_visits"] == {"planner": 2, "verifier": 1}
    assert overview["tool_calls"] == 2
    assert overview["failed_tool_calls"] == 1
    assert overview["approval_count"] == 1
    assert overview["checkpoint_count"] == 1
    assert overview["handoff_count"] == 1
    assert json.loads((recorder.root / "trace.json").read_text(encoding="utf-8")) == overview
    events = read_events(recorder)
    assert events[0]["type"] == "run_start"
    assert "runtime" not in events[0]["data"]["inputs"]
    assert events[-1]["type"] == "run_end"
    assert [event["sequence"] for event in events] == list(range(1, len(events) + 1))
    timeline = (recorder.root / "timeline.md").read_text(encoding="utf-8")
    assert "任务" in timeline
    assert "planner → codeAgent" in timeline
    assert "failed: 1" in timeline
    assert recorder.end(status="failed", latest_node="unused", final_state={}) == overview
    assert len(read_events(recorder)) == len(events)


@pytest.mark.parametrize("count", [0, 18, 19, 20, 98, 99, 150])
def test_bounded_timeline_head_and_tail(traced_state, count):
    recorder = TraceRecorder(traced_state)
    recorder.start({"task": "Task"})
    for step in range(count):
        recorder.record_custom_event({"type": "custom", "step": step})
    overview = recorder.end(status="completed", latest_node="final", final_state={})
    total = count + 2
    head, tail = overview["timeline_head"], overview["timeline_tail"]
    assert len(head) == min(20, total)
    assert len(tail) == min(80, max(0, total - 20))
    assert overview["timeline_omitted"] == max(0, total - 100)
    assert head[0]["sequence"] == 1
    assert (tail or head)[-1]["sequence"] == total
    sequences = [entry["sequence"] for entry in head + tail]
    assert len(sequences) == len(set(sequences))
    assert len(read_events(recorder)) == total
    if total > 100:
        markdown = (recorder.root / "timeline.md").read_text(encoding="utf-8")
        assert f"{total - 100} events omitted" in markdown


def test_resume_metadata_and_generated_ids(state):
    runtime = replace(state, trace_mode="on")
    recorder = TraceRecorder(runtime)
    other = TraceRecorder(runtime)
    assert recorder.trace_id != other.trace_id
    resume = {"type": "checkpoint_resumed", "data": {"git_commit": "abc"}}
    recorder.start({"task": "Restored task"}, resumed=True, resume_event=resume)
    start = read_events(recorder)[0]
    assert start["data"]["resumed"] is True
    assert start["data"]["resume_event"] == resume


def test_trace_serializes_and_redacts_without_mutating(traced_state, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "private-test-key")
    message = AIMessage(
        content="hello", additional_kwargs={"reasoning_content": "private reasoning"}
    )
    event = {"type": "model_response", "data": {
        "message": message, "path": traced_state.workspace,
        "api_key": "other-secret", "summary": "private-test-key appears here",
    }}
    recorder = TraceRecorder(traced_state)
    recorder.start({"task": "Task"})
    recorder.record_custom_event(event)
    recorder.end(status="completed", latest_node="final", final_state={"messages": [message]})
    contents = "".join(path.read_text(encoding="utf-8") for path in recorder.root.iterdir())
    assert "private-test-key" not in contents
    assert "other-secret" not in contents
    assert "private reasoning" not in contents
    assert "[REDACTED]" in contents
    assert event["data"]["api_key"] == "other-secret"
    assert message.additional_kwargs["reasoning_content"] == "private reasoning"


def test_raw_tool_messages_and_error_status_are_counted(traced_state):
    recorder = TraceRecorder(traced_state)
    recorder.start({})
    recorder.record_custom_event({"event": "tool_call", "tool": "BashTool"})
    recorder.record_custom_event({"event": "tool_result", "message": ToolMessage(
        content='{"ok": false, "requires_approval": true}', tool_call_id="call-1", status="error"
    )})
    recorder.record_custom_event({"type": "tool_result", "data": {"tool_status": "error"}})
    assert recorder.tool_calls == 1
    assert recorder.failed_tool_calls == 2
    assert recorder.approval_count == 1


@pytest.mark.parametrize("trace_id", ["../outside", "/outside", "a/b", "a\\b", ".", ""])
def test_unsafe_ids_rejected_or_empty_id_generated(state, trace_id):
    runtime = replace(state, trace_mode="on", trace_id=trace_id)
    if trace_id:
        with pytest.raises(ValueError, match="trace_id"):
            TraceRecorder(runtime)
    else:
        assert TraceRecorder(runtime).trace_id.startswith("trace-")


def test_existing_trace_id_preserves_original_events(traced_state):
    recorder = TraceRecorder(traced_state)
    recorder.start({"task": "Original task"})
    original = (recorder.root / "events.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        TraceRecorder(traced_state).start({"task": "Different task"})
    assert (recorder.root / "events.jsonl").read_bytes() == original


def test_recording_requires_start_and_disallows_events_after_end(traced_state):
    recorder = TraceRecorder(traced_state)
    with pytest.raises(RuntimeError, match="start"):
        recorder.record_custom_event({"type": "custom"})
    recorder.start({})
    recorder.end(status="completed", latest_node="final", final_state={})
    with pytest.raises(RuntimeError, match="ended"):
        recorder.record_custom_event({"type": "custom"})


@pytest.mark.parametrize("failed", [False, True])
def test_agent_trace_tracks_execution_and_failures(traced_state, monkeypatch, failed):
    class Workflow:
        def stream(self, inputs, **kwargs):
            yield "custom", {"event": "tool_call", "node": "codeAgent", "tool": "BashTool",
                             "tool_call_id": "call-1", "args": {"command": "uv sync"}}
            yield "custom", {"event": "tool_result", "node": "codeAgent", "tool": "BashTool",
                             "tool_call_id": "call-1", "result": {
                                 "ok": False, "requires_approval": True, "exit_code": None,
                             }}
            yield "updates", {"planner": {"plan_summary": "Plan"}}
            if failed:
                raise RuntimeError("Model unavailable")
            yield "updates", {"verifier": {"attempts": 1, "passed": True}}
            yield "updates", {"final": {"final_answer": "done"}}

    monkeypatch.setattr(agent, "build_workflow", Workflow)
    if failed:
        with pytest.raises(RuntimeError, match="Model unavailable"):
            list(agent.run_agent("Task", traced_state))
    else:
        events = list(agent.run_agent("Task", traced_state))
        assert events[-1]["data"]["final_answer"] == "done"
    path = TraceRecorder(traced_state).root / "trace.json"
    overview = json.loads(path.read_text(encoding="utf-8"))
    assert overview["status"] == ("failed" if failed else "completed")
    assert overview["node_visits"]["planner"] == 1
    assert overview["tool_calls"] == 1
    assert overview["failed_tool_calls"] == 1
    assert overview["approval_count"] == 1


def test_generator_close_finalizes_interrupted_trace(traced_state):
    stream = agent.run_agent("Task", traced_state)
    assert next(stream)["type"] == "start"
    stream.close()
    overview = json.loads((TraceRecorder(traced_state).root / "trace.json").read_text())
    assert overview["status"] == "interrupted"


def test_checkpoints_exclude_and_preserve_trace_files(traced_state):
    recorder = TraceRecorder(traced_state)
    recorder.start({"task": "Task"})
    assert workspace_manifest(traced_state.workspace) == []
    state = replace(traced_state, checkpoint_mode="light")
    manager = CheckpointManager(state, "Task")
    manager.save({})
    recorder.record_custom_event({"type": "custom"})
    manager.load_resume_inputs(state)
    assert len(read_events(recorder)) == 2


def test_cli_exposes_structured_trace_modes(state, monkeypatch):
    cli = importlib.import_module("mokioclaw.cli.app")
    captured = {}

    def run_task(task, runtime, **kwargs):
        captured["runtime"] = runtime
        return "done"

    monkeypatch.setattr(cli, "run_task", run_task)
    result = CliRunner().invoke(cli.app, [
        "Task", "--workspace", str(state.workspace),
        "--no-trace", "--trace-mode", "on", "--trace-id", "chosen",
    ])
    assert result.exit_code == 0, result.output
    assert captured["runtime"].trace_mode == "on"
    assert captured["runtime"].trace_id == "chosen"
    result = CliRunner().invoke(cli.app, ["Task", "--trace-mode", "invalid"])
    assert result.exit_code == 2


def test_agent_counts_saved_checkpoints_in_trace(traced_state, monkeypatch):
    state = replace(traced_state, checkpoint_mode="light")

    class Workflow:
        def stream(self, inputs, **kwargs):
            yield "updates", {"verifier": {"passed": True, "attempts": 1}}
            yield "updates", {"final": {"final_answer": "done"}}

    monkeypatch.setattr(agent, "build_workflow", Workflow)
    events = list(agent.run_agent("Task", state))
    overview = json.loads((TraceRecorder(state).root / "trace.json").read_text(encoding="utf-8"))
    assert overview["checkpoint_count"] == 3
    assert overview["checkpoint_count"] == sum(
        event["type"] == "checkpoint_saved" for event in events
    )
    manifest = json.loads(
        (CheckpointManager(state).root / "checkpoint.json").read_text(encoding="utf-8")
    )["workspace_manifest"]
    assert manifest == []


def test_cli_writes_complete_trace_files(state, monkeypatch):
    cli = importlib.import_module("mokioclaw.cli.app")

    class Workflow:
        def stream(self, inputs, **kwargs):
            yield "updates", {"verifier": {"passed": True, "attempts": 1}}
            yield "updates", {"final": {"final_answer": "done"}}

    monkeypatch.setattr(agent, "build_workflow", Workflow)
    result = CliRunner().invoke(cli.app, [
        "Task", "--workspace", str(state.workspace), "--checkpoint-mode", "off",
        "--no-trace", "--trace-mode", "on", "--trace-id", "cli-trace",
    ])
    assert result.exit_code == 0, result.output
    root = state.workspace / ".mokioclaw" / "traces" / "cli-trace"
    assert {path.name for path in root.iterdir()} == {"trace.json", "events.jsonl", "timeline.md"}
    assert json.loads((root / "trace.json").read_text(encoding="utf-8"))["status"] == "completed"
