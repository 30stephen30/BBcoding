import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from mokioclaw.agents import code_agent
from mokioclaw.graph import nodes
from mokioclaw.graph.state import MokioGraphState
from mokioclaw.graph.workflow import build_workflow
from mokioclaw.tools.registry import build_read_only_tools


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


def call(name, args, id="call"):
    return AIMessage(
        content="",
        additional_kwargs={"reasoning_content": "preserve provider reasoning"},
        tool_calls=[{"name": name, "args": args, "id": id, "type": "tool_call"}],
    )


def plan():
    return {
        "plan_summary": "Create a greeting file",
        "todos": [{"id": "write", "content": "Write greeting", "status": "pending", "note": ""}],
        "acceptance_criteria": ["hello.txt contains hello"],
        "verification_commands": [],
    }


def report(passed=True, **updates):
    return {
        "passed": passed,
        "reason": "Verified" if passed else "Greeting is missing",
        "checks": [{"name": "Greeting", "passed": passed, "detail": "Inspected hello.txt"}],
        "recommended_next_instruction": "" if passed else "Create the missing greeting",
        **updates,
    }


@pytest.fixture
def graph_state(state):
    return {"task": "Create hello.txt", "runtime": state, "max_attempts": 2, **plan()}


def use_model(monkeypatch, responses):
    model = FakeModel(responses)
    monkeypatch.setattr(nodes, "create_model", lambda: model)
    return model


def test_planner_creates_validated_plan(graph_state, monkeypatch):
    graph_state.pop("todos")
    model = use_model(monkeypatch, [call("TodoWriteTool", plan()), AIMessage(content="Plan ready")])
    result = nodes.planner_node(graph_state)
    assert {key: result[key] for key in plan()} == plan()
    assert result["planner_summary"] == "Plan ready"
    assert result["context_next_node"] == "verifier"
    assert model.tools[0].name == "TodoWriteTool"
    assert json.loads(model.histories[0][1].content)["task"] == graph_state["task"]


def test_planner_coordinates_even_with_existing_plan(graph_state, monkeypatch):
    model = use_model(monkeypatch, [call("TodoWriteTool", plan()), AIMessage(content="Plan ready")])
    result = nodes.planner_node(graph_state)
    assert {key: result[key] for key in plan()} == plan()
    assert len(model.histories) == 2


def test_planner_revises_using_failure_and_next_instruction(graph_state, monkeypatch):
    graph_state.update(
        passed=False,
        attempts=1,
        last_error="File missing",
        recommended_next_instruction="Write the file first",
    )
    revised = {**plan(), "plan_summary": "Repair missing file"}
    model = use_model(monkeypatch, [call("TodoWriteTool", revised), AIMessage(content="Revised")])
    assert nodes.planner_node(graph_state)["plan_summary"] == "Repair missing file"
    context = json.loads(model.histories[0][1].content)
    assert context["last_error"] == "File missing"
    assert context["recommended_next_instruction"] == "Write the file first"
    assert context["todos"] == graph_state["todos"]


@pytest.mark.parametrize("invalid", ["status", "duplicate", "tool", "invalid_json"])
def test_planner_rejects_invalid_plans(graph_state, monkeypatch, invalid):
    graph_state.pop("todos")
    data = plan()
    if invalid == "status":
        data["todos"][0]["status"] = "unknown"
    elif invalid == "duplicate":
        data["todos"].append(dict(data["todos"][0]))
    response = (
        AIMessage(content="not JSON")
        if invalid == "invalid_json"
        else call("Unknown" if invalid == "tool" else "TodoWriteTool", data)
    )
    use_model(monkeypatch, [response, AIMessage(content="Unable to plan")])
    with pytest.raises(ValueError):
        nodes.planner_node(graph_state)


def test_actor_executes_tools_and_persists_todos_without_mutating_input(graph_state, monkeypatch):
    previous = HumanMessage(content="Previous context", id="previous")
    graph_state["messages"] = [previous]
    action = call("FileWriteTool", {"file_path": "hello.txt", "content": "hello"}, "write")
    update = call("TodoUpdateTool", {"id": "write", "status": "completed", "note": "Written"})
    model = use_model(monkeypatch, [action, update, AIMessage(content="Greeting created")])
    result = nodes.actor_node(graph_state)
    assert (graph_state["runtime"].workspace / "hello.txt").read_text() == "hello"
    assert result["last_actor_summary"] == "Greeting created"
    assert result["todos"][0]["status"] == "completed"
    assert result["todos"][0]["note"] == "Written"
    assert graph_state["todos"][0]["status"] == "pending"
    assert graph_state["messages"] == [previous]
    assert previous not in result["messages"]
    assert previous in model.histories[0]
    assert action in model.histories[1]
    assert action.additional_kwargs["reasoning_content"] == "preserve provider reasoning"
    observations = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in observations] == ["write", "call"]


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("Unknown", {}),
        ("TodoUpdateTool", {"id": "missing", "status": "completed"}),
        ("TodoUpdateTool", {"id": "write", "status": "invalid"}),
    ],
)
def test_actor_returns_tool_errors_to_model(graph_state, monkeypatch, tool, args):
    model = use_model(monkeypatch, [call(tool, args), AIMessage(content="Recovered")])
    assert nodes.actor_node(graph_state)["last_actor_summary"] == "Recovered"
    assert model.histories[1][-1].status == "error"
    assert model.histories[1][-1].tool_call_id == "call"


def test_actor_enforces_ten_loops(graph_state, monkeypatch):
    model = use_model(
        monkeypatch,
        [call("GrepTool", {"pattern": "hello"}, str(step)) for step in range(10)],
    )
    result = nodes.actor_node(graph_state)
    assert len(model.histories) == 10
    assert "within 10 model steps" in result["last_actor_summary"]
    assert isinstance(result["messages"][-1], AIMessage)


def test_actor_streams_events_through_langgraph(graph_state, monkeypatch):
    use_model(monkeypatch, [call("GrepTool", {"pattern": "hello"}), AIMessage(content="Done")])
    graph = StateGraph(MokioGraphState)
    graph.add_node("actor", nodes.actor_node)
    graph.add_edge(START, "actor")
    graph.add_edge("actor", END)
    chunks = list(graph.compile().stream(graph_state, stream_mode=["custom", "updates"]))
    events = [data for mode, data in chunks if mode == "custom"]
    assert [event["event"] for event in events] == [
        "model_start",
        "model_response",
        "tool_start",
        "tool_result",
        "model_start",
        "model_response",
        "final",
    ]
    assert all(event["node"] == "actor" for event in events)
    updates = [data for mode, data in chunks if mode == "updates"]
    assert updates[-1]["actor"]["last_actor_summary"] == "Done"


def test_verifier_uses_read_only_inspection_and_marks_completed(graph_state, monkeypatch):
    (graph_state["runtime"].workspace / "hello.txt").write_text("hello")
    graph_state.update(
        attempts=1, last_error="Earlier failure", last_actor_summary="Created greeting"
    )
    model = use_model(
        monkeypatch,
        [call("FileReadTool", {"file_path": "hello.txt"}), AIMessage(content=json.dumps(report()))],
    )
    result = nodes.verifier_node(graph_state)
    assert {tool.name for tool in model.tools} == {
        "FileReadTool",
        "GrepTool",
        "GlobTool",
        "NotepadReadTool",
    }
    assert model.histories[1][-1].content == "hello"
    context = json.loads(model.histories[0][1].content)
    assert context["last_actor_summary"] == "Created greeting"
    assert context["acceptance_criteria"] == graph_state["acceptance_criteria"]
    assert result["passed"] is True
    assert result["attempts"] == 2
    assert result["context_next_node"] == "final"
    assert result["last_error"] == ""
    assert result["todos"][0]["status"] == "completed"
    assert graph_state["todos"][0]["status"] == "pending"


def test_read_only_tools_exclude_shell_and_mutation(graph_state):
    assert {tool.name for tool in build_read_only_tools(graph_state["runtime"])} == {
        "FileReadTool",
        "GrepTool",
    }


def test_verifier_cannot_execute_write_tool(graph_state, monkeypatch):
    model = use_model(
        monkeypatch,
        [
            call("FileWriteTool", {"file_path": "unexpected.txt", "content": "bad"}),
            AIMessage(content=json.dumps(report(False))),
        ],
    )
    assert nodes.verifier_node(graph_state)["passed"] is False
    assert model.histories[1][-1].status == "error"
    assert not (graph_state["runtime"].workspace / "unexpected.txt").exists()


def test_failed_commands_override_llm_pass_and_all_commands_run(graph_state, monkeypatch):
    graph_state["verification_commands"] = ["exit 7", "exit 0"]
    graph_state["todos"][0].update(status="completed", note="Actor claimed done")
    model = use_model(monkeypatch, [AIMessage(content=json.dumps(report()))])
    result = nodes.verifier_node(graph_state)
    assert result["passed"] is False
    assert [item["exit_code"] for item in result["verification_results"]] == [7, 0]
    assert result["context_next_node"] == "planner"
    assert [item["ok"] for item in result["verification_results"]] == [False, True]
    assert "exit 7" in result["last_error"]
    assert "exit 7" in result["verification_reason"]
    assert result["recommended_next_instruction"]
    assert result["todos"][0]["status"] == "pending"
    assert "Actor claimed done" in result["todos"][0]["note"]
    assert "exit 7" in result["todos"][0]["note"]
    context = json.loads(model.histories[0][1].content)
    assert context["verification_results"] == result["verification_results"]


@pytest.mark.parametrize("failure", ["timeout", "exception"])
def test_command_timeout_and_start_failure_are_verification_failures(
    graph_state, monkeypatch, failure
):
    graph_state["verification_commands"] = ["check"]

    def run(self, command):
        if failure == "exception":
            raise OSError("Cannot start shell")
        return {"exit_code": 0, "stdout": "partial", "stderr": "", "timed_out": True}

    monkeypatch.setattr(nodes.BashTool, "run", run)
    use_model(monkeypatch, [AIMessage(content=json.dumps(report()))])
    result = nodes.verifier_node(graph_state)
    assert result["passed"] is False
    assert result["verification_results"][0]["ok"] is False
    assert result["verification_results"][0]["stderr"]
    if failure == "exception":
        assert result["verification_results"][0]["exit_code"] is None


@pytest.mark.parametrize(
    "content",
    [
        "not JSON",
        json.dumps({"passed": True}),
        json.dumps(report(checks=[])),
        json.dumps(report(passed="true")),
        json.dumps(report(checks=[{"name": "Failed check", "passed": False, "detail": "missing"}])),
    ],
)
def test_invalid_or_contradictory_verifier_reports_fail_closed(graph_state, monkeypatch, content):
    use_model(monkeypatch, [AIMessage(content=content)])
    result = nodes.verifier_node(graph_state)
    assert result["passed"] is False
    assert result["attempts"] == 1
    assert result["last_error"]


def test_verifier_retries_after_model_failure(graph_state, monkeypatch):
    def fail():
        raise RuntimeError("Provider unavailable")

    monkeypatch.setattr(nodes, "create_model", fail)
    result = nodes.verifier_node(graph_state)
    assert result["passed"] is False
    assert result["attempts"] == 1
    assert "Provider unavailable" in result["last_error"]
    assert result["context_next_node"] == "planner"
    assert nodes.verifier_route(result) == "planner"


def test_verifier_loop_limit_counts_as_failed_attempt(graph_state, monkeypatch):
    model = use_model(
        monkeypatch,
        [call("GrepTool", {"pattern": "hello"}, str(step)) for step in range(10)],
    )
    result = nodes.verifier_node(graph_state)
    assert len(model.histories) == 10
    assert result["passed"] is False
    assert result["attempts"] == 1
    assert "within 10 model steps" in result["last_error"]


def test_verifier_accepts_fenced_json(graph_state, monkeypatch):
    use_model(monkeypatch, [AIMessage(content=f"```json\n{json.dumps(report())}\n```")])
    assert nodes.verifier_node(graph_state)["passed"] is True


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({"passed": True, "attempts": 1, "max_attempts": 3}, "final"),
        ({"passed": False, "attempts": 3, "max_attempts": 3}, "final"),
        ({"passed": False, "attempts": 4, "max_attempts": 3}, "final"),
        ({"passed": False, "attempts": 1, "max_attempts": 3}, "planner"),
    ],
)
def test_verifier_route(state, expected):
    assert nodes.verifier_route(state) == expected


def test_graph_replans_after_failure_and_preserves_state_and_message_history(
    graph_state, monkeypatch, token_counter
):
    graph_state.pop("todos")
    graph_state["messages"] = [HumanMessage(content="Original task", id="original")]
    graph_state["research_notes"] = "Existing reliable findings"
    graph_state["sources"] = [{"url": "https://example.org/docs", "title": "Docs"}]
    planner = FakeModel(
        [
            call("TodoWriteTool", plan()),
            call("CallCodeAgentTool", {"instruction": "Create greeting"}),
            AIMessage(content="First attempt delegated"),
        ]
    )
    actor = FakeModel([AIMessage(content="Not done yet")])
    verifier = FakeModel([AIMessage(content=json.dumps(report(False)))])
    replanner = FakeModel(
        [
            call("TodoWriteTool", plan()),
            call("CallCodeAgentTool", {"instruction": "Create the missing greeting"}),
            AIMessage(content="Repair delegated"),
        ]
    )
    repair_actor = FakeModel(
        [
            call("FileWriteTool", {"file_path": "hello.txt", "content": "hello"}),
            AIMessage(content="Repaired"),
        ]
    )
    final_verifier = FakeModel(
        [call("FileReadTool", {"file_path": "hello.txt"}), AIMessage(content=json.dumps(report()))]
    )
    models = iter(
        [
            planner,
            token_counter,
            verifier,
            token_counter,
            replanner,
            token_counter,
            final_verifier,
            token_counter,
        ]
    )
    code_models = iter([actor, repair_actor])
    monkeypatch.setattr(nodes, "create_model", lambda: next(models))
    monkeypatch.setattr(code_agent, "create_model", lambda: next(code_models))
    result = build_workflow().invoke(graph_state)
    assert result["passed"] is True
    assert result["attempts"] == 2
    assert "Status: PASSED" in result["final_answer"]
    assert "Repaired" in result["final_answer"]
    assert result["last_error"] == ""
    assert result["verification_checks"][0]["passed"] is True
    assert result["todos"][0]["status"] == "completed"
    assert result["messages"][0].id == "original"
    assert sum(message.id == "original" for message in result["messages"]) == 1
    assert any(message.content == "Not done yet" for message in result["messages"])
    revision_context = json.loads(replanner.histories[0][1].content)
    assert "Greeting is missing" in revision_context["last_error"]
    assert revision_context["recommended_next_instruction"] == "Create the missing greeting"
    assert revision_context["research_notes"] == "Existing reliable findings"
    assert revision_context["sources"] == graph_state["sources"]
    assert len(result["agent_handoffs"]) == 2
    assert result["agent_handoffs"][-1]["instruction"] == "Create the missing greeting"
