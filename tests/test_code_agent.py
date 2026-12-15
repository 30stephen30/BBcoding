import json
from copy import deepcopy
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import ToolException

from mokioclaw.agents import code_agent
from mokioclaw.tools.bash_tool import _shell_command
from mokioclaw.tools.notepad_tools import NOTEPAD_PATH, NotepadAppendTool, NotepadReadTool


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


def use_model(monkeypatch, *responses):
    model = FakeModel(responses)
    monkeypatch.setattr(code_agent, "create_model", lambda: model)
    return model


def call(name, args, id="call-1"):
    return {"name": name, "args": args, "id": id, "type": "tool_call"}


@pytest.fixture
def agent_state(state):
    return {
        "task": "Write a greeting",
        "runtime": state,
        "todos": [{"id": "write", "content": "Write greeting", "status": "pending", "note": ""}],
    }


def test_context_and_memory_extension_point(agent_state, monkeypatch):
    memory = {"durable": {"decision": "Use UTF-8"}}
    snapshot = Mock(return_value=memory)
    monkeypatch.setattr(code_agent, "build_memory_snapshot", snapshot)
    agent_state.update(
        session_context={"summary": "Continue implementation"},
        plan_summary="Write then verify",
        research_notes=[{"summary": "Use official facts", "sources": ["https://example.org"]}],
        sources=[{"url": "https://example.org"}],
        last_error="Prior check failed",
        messages=[HumanMessage(content="Previous instruction")],
    )
    model = use_model(monkeypatch, AIMessage(content="No changes needed"))
    result = code_agent.run_code_agent(agent_state, "Implement step one")
    snapshot.assert_called_once_with(agent_state)
    assert isinstance(model.histories[0][0], SystemMessage)
    assert model.histories[0][0].content == code_agent.CODE_AGENT_PROMPT
    assert isinstance(model.histories[0][1], HumanMessage)
    context = json.loads(model.histories[0][1].content)
    assert context["task"] == agent_state["task"]
    assert context["instruction"] == "Implement step one"
    assert context["session_context"] == agent_state["session_context"]
    assert context["memory"] == memory
    assert context["todos"] == agent_state["todos"]
    assert context["research_notes"] == agent_state["research_notes"]
    assert context["sources"] == agent_state["sources"]
    assert "recent_messages" not in context
    assert result["summary"] == "No changes needed"
    assert result["tool_events"] == []
    assert {tool.name for tool in model.tools} == {
        "FileReadTool",
        "FileWriteTool",
        "FileEditTool",
        "GrepTool",
        "GlobTool",
        "BashTool",
        "TodoUpdateTool",
        "NotepadReadTool",
        "NotepadAppendTool",
    }
    assert all("state" not in tool.args for tool in model.tools)


def test_memory_snapshot_uses_current_runtime_state(agent_state):
    agent_state["memory"] = {"stale": "Old placeholder"}
    snapshot = code_agent.build_memory_snapshot(agent_state)
    assert snapshot["working_memory"]["node"] == "codeAgent"
    assert snapshot["working_memory"]["task"] == agent_state["task"]
    assert "stale" not in snapshot
    snapshot["working_memory"]["todos"][0]["status"] = "completed"
    assert agent_state["todos"][0]["status"] == "pending"


def test_real_tools_sequential_execution_persistence_and_events(agent_state, monkeypatch):
    shell, _ = _shell_command("unused")
    command = "cat hello.txt" if shell == "bash" else "Get-Content hello.txt"
    start = AIMessage(
        content="",
        additional_kwargs={"reasoning_content": "Keep provider reasoning"},
        tool_calls=[
            call("TodoUpdateTool", {"id": "write", "status": "in_progress"}, "start"),
            call("FileWriteTool", {"file_path": "hello.txt", "content": "hello"}, "write"),
            call("FileReadTool", {"file_path": "hello.txt"}, "read"),
            call(
                "FileEditTool",
                {"file_path": "hello.txt", "old_text": "hello", "new_text": "hello world"},
                "edit",
            ),
            call("NotepadAppendTool", {"content": "Important file: hello.txt"}, "note"),
            call("NotepadReadTool", {}, "recover"),
            call("BashTool", {"command": command}, "check"),
            call(
                "TodoUpdateTool",
                {"id": "write", "status": "completed", "note": "File written and checked"},
                "finish",
            ),
        ],
    )
    model = use_model(monkeypatch, start, AIMessage(content="Changed hello.txt; checked contents"))
    events = []
    persisted_statuses = []

    def writer(event):
        events.append(event)
        if event["type"] == "tool_result" and event["tool"] == "TodoUpdateTool":
            path = agent_state["runtime"].workspace / code_agent.TODOS_PATH
            persisted_statuses.append(json.loads(path.read_text(encoding="utf-8"))[0]["status"])

    previous = deepcopy(agent_state["todos"])
    result = code_agent.run_code_agent(agent_state, "Implement", writer=writer)
    assert result["ok"] is True
    assert result["todos"][0]["status"] == "completed"
    assert result["todos"][0]["note"] == "File written and checked"
    assert agent_state["todos"] == previous
    assert persisted_statuses == ["in_progress", "completed"]
    assert (agent_state["runtime"].workspace / "hello.txt").read_text() == "hello world"
    observations = [m for m in model.histories[1] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in observations] == [c["id"] for c in start.tool_calls]
    assert all(m.status == "success" for m in observations)
    assert "Important file: hello.txt" in observations[5].content
    check = json.loads(observations[6].content)
    assert check["exit_code"] == 0
    assert "hello world" in check["stdout"]
    assert model.histories[1][2] is start
    assert model.histories[1][2].additional_kwargs["reasoning_content"]
    assert result["messages"][-1].text == result["summary"]
    tool_events = [e for e in events if e["type"] in {"tool_call", "tool_result"}]
    assert result["tool_events"] == tool_events
    assert [e["type"] for e in tool_events] == ["tool_call", "tool_result"] * 8
    assert tool_events[-1]["result"]["status"] == "completed"
    assert all(e["node"] == "codeAgent" for e in events)


def test_blocked_todo_is_durable(agent_state, monkeypatch):
    use_model(
        monkeypatch,
        AIMessage(
            tool_calls=[
                call(
                    "TodoUpdateTool", {"id": "write", "status": "blocked", "note": "Missing input"}
                )
            ],
            content="",
        ),
        AIMessage(content="Blocked by missing input"),
    )
    result = code_agent.run_code_agent(agent_state, "Implement")
    saved = json.loads(
        (agent_state["runtime"].workspace / code_agent.TODOS_PATH).read_text(encoding="utf-8")
    )
    assert saved == result["todos"]
    assert saved[0]["status"] == "blocked"
    assert saved[0]["note"] == "Missing input"


@pytest.mark.parametrize(
    "tool,args",
    [
        ("Unknown", {}),
        ("TodoUpdateTool", {"id": "missing", "status": "completed"}),
        ("TodoUpdateTool", {"id": "write", "status": "invalid"}),
        ("FileReadTool", {"file_path": "../outside.txt"}),
        ("BashTool", {"command": ""}),
    ],
)
def test_tool_errors_return_to_model(agent_state, monkeypatch, tool, args):
    model = use_model(
        monkeypatch,
        AIMessage(content="", tool_calls=[call(tool, args)]),
        AIMessage(content="Recovered"),
    )
    result = code_agent.run_code_agent(agent_state, "Implement")
    observation = model.histories[1][-1]
    assert isinstance(observation, ToolMessage)
    assert observation.status == "error"
    assert observation.tool_call_id == "call-1"
    assert result["tool_events"][1]["tool_status"] == "error"
    assert result["todos"] == agent_state["todos"]
    assert result["summary"] == "Recovered"
    assert not (agent_state["runtime"].workspace / code_agent.TODOS_PATH).exists()


def test_failed_persistence_does_not_commit_progress_and_can_retry(agent_state, monkeypatch):
    saved = []

    def persist(runtime, todos):
        saved.append(deepcopy(todos))
        if len(saved) == 1:
            raise OSError("disk unavailable")

    monkeypatch.setattr(code_agent, "persist_todos", persist)
    action = call("TodoUpdateTool", {"id": "write", "status": "in_progress"})
    model = use_model(
        monkeypatch,
        AIMessage(content="", tool_calls=[action]),
        AIMessage(content="", tool_calls=[{**action, "id": "retry"}]),
        AIMessage(content="Updated"),
    )
    result = code_agent.run_code_agent(agent_state, "Implement")
    assert model.histories[1][-1].status == "error"
    assert "disk unavailable" in model.histories[1][-1].content
    assert model.histories[2][-1].status == "success"
    assert result["todos"][0]["status"] == "in_progress"
    assert agent_state["todos"][0]["status"] == "pending"


def test_default_loop_limit_keeps_observations(agent_state, monkeypatch):
    model = use_model(
        monkeypatch,
        *[
            AIMessage(content="Still working", tool_calls=[call("GrepTool", {"pattern": "hello"})])
            for _ in range(10)
        ],
    )
    result = code_agent.run_code_agent(agent_state, "Implement")
    assert len(model.histories) == 10
    assert "within 10 model steps" in result["summary"]
    assert len(result["tool_events"]) == 20
    assert isinstance(result["messages"][-1], ToolMessage)


def test_custom_loop_limit(agent_state, monkeypatch):
    model = use_model(monkeypatch, AIMessage(content="", tool_calls=[call("NotepadReadTool", {})]))
    result = code_agent.run_code_agent(agent_state, "Implement", max_loops=1)
    assert len(model.histories) == 1
    assert "within 1 model steps" in result["summary"]


def test_invalid_loop_limit_has_no_side_effects(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(code_agent, "create_model", factory)
    with pytest.raises(ValueError, match="max_loops"):
        code_agent.run_code_agent({}, "Implement", max_loops=0)
    factory.assert_not_called()


def test_invalid_tool_call_is_rejected(agent_state, monkeypatch):
    use_model(
        monkeypatch,
        AIMessage(
            content="",
            invalid_tool_calls=[
                {"name": "FileWriteTool", "args": "{", "id": "invalid", "error": "Invalid JSON"}
            ],
        ),
    )
    with pytest.raises(ValueError, match="invalid tool-call arguments"):
        code_agent.run_code_agent(agent_state, "Implement")


def test_notepad_survives_tool_instances(state):
    assert NotepadReadTool(state).run() == "No notes recorded."
    NotepadAppendTool(state).run("Decision: 使用 UTF-8")
    NotepadAppendTool(state).run("Next: run checks\n")
    assert NotepadReadTool(state).run() == "Decision: 使用 UTF-8\nNext: run checks\n"
    with pytest.raises(ToolException, match="must not be empty"):
        NotepadAppendTool(state).run(" ")


def test_notepad_rejects_hard_linked_file(state):
    outside = state.workspace.parent / "outside.md"
    outside.write_text("private", encoding="utf-8")
    note = state.workspace / NOTEPAD_PATH
    note.parent.mkdir()
    note.hardlink_to(outside)
    for tool, args in [(NotepadReadTool(state), ()), (NotepadAppendTool(state), ("note",))]:
        with pytest.raises(ToolException, match="Hard-linked"):
            tool.run(*args)
    assert outside.read_text() == "private"
