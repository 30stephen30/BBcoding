import json

import pytest
from langchain_core.messages import AIMessage

from mokioclaw.agents import code_agent
from mokioclaw.graph import nodes
from mokioclaw.graph.workflow import build_complex_workflow, build_workflow
from mokioclaw.prompts import stage2


class FakeModel:
    def __init__(self, content):
        self.content = content
        self.histories = []

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def invoke(self, messages):
        self.histories.append(list(messages))
        return AIMessage(content=self.content)


def json_plan():
    return {
        "plan_summary": "Create a tested greeting",
        "todos": ["Write a test", "Implement the greeting", "Run a demo"],
        "acceptance_criteria": ["Greeting matches the task"],
        "verification_commands": [],
    }


def test_build_workflow_needs_no_model_or_credentials(monkeypatch):
    def fail():
        raise AssertionError("Building a graph must not call a model")

    monkeypatch.setattr(nodes, "create_model", fail)
    assert callable(build_workflow().invoke)
    assert callable(build_complex_workflow().invoke)


@pytest.mark.parametrize("passed", [True, False])
def test_final_node_formats_recorded_result_without_model(monkeypatch, passed):
    def fail():
        raise AssertionError("Final formatting must not call a model")

    monkeypatch.setattr(nodes, "create_model", fail)
    state = {
        "task": "Create greeting",
        "passed": passed,
        "attempts": 2,
        "max_attempts": 2,
        "last_actor_summary": "Created greeting",
        "verification_reason": "Verified" if passed else "Greeting is wrong",
        "last_error": "" if passed else "Actual greeting differs from expected",
        "recommended_next_instruction": "" if passed else "Correct the greeting",
    }
    answer = nodes.final_node(state)["final_answer"]
    assert f"Status: {'PASSED' if passed else 'FAILED'}" in answer
    assert "2/2" in answer
    assert "Created greeting" in answer
    if passed:
        assert "Verified" in answer
    else:
        assert "Actual greeting differs from expected" in answer
        assert "Correct the greeting" in answer
    assert "final_answer" not in state


def test_final_node_without_passed_flag_reports_failure():
    assert "Status: FAILED" in nodes.final_node({})["final_answer"]


def test_plan_update_normalizes_plain_json_todos(state):
    result = nodes._plan_update(json_plan(), {"task": "Create greeting", "runtime": state})
    assert [todo["content"] for todo in result["todos"]] == json_plan()["todos"]
    assert all(todo["status"] == "pending" and todo["note"] == "" for todo in result["todos"])
    assert len({todo["id"] for todo in result["todos"]}) == 3


def test_json_replanning_retains_existing_todo_ids_and_progress(state):
    result = nodes._plan_update(
        json_plan(),
        {
            "task": "Create greeting",
            "runtime": state,
            "passed": False,
            "last_error": "Demo failed",
            "todos": [
                {"id": "existing", "content": "Write a test", "status": "completed", "note": "OK"},
                {"id": "todo-2", "content": "Old work", "status": "pending", "note": ""},
            ],
        },
    )
    assert result["todos"][0] == {
        "id": "existing",
        "content": "Write a test",
        "status": "completed",
        "note": "OK",
    }
    assert len({todo["id"] for todo in result["todos"]}) == 3
    assert result["todos"][1]["id"] != "todo-2"


@pytest.mark.parametrize("invalid_todo", ["", "   ", 42])
def test_planner_rejects_invalid_json_todos(state, monkeypatch, invalid_todo):
    with pytest.raises(ValueError):
        nodes._plan_update({**json_plan(), "todos": [invalid_todo]}, {"runtime": state})


@pytest.mark.parametrize("passes_on", [1, 2, None])
def test_workflow_returns_passed_or_failed_and_stops_at_attempt_limit(
    state, monkeypatch, passes_on, token_counter
):
    class SupervisorModel(FakeModel):
        def invoke(self, messages):
            if len(messages) == 2:
                payload = nodes._plan_update(json_plan(), {})
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "TodoWriteTool",
                            "args": payload,
                            "id": "plan",
                            "type": "tool_call",
                        },
                        {
                            "name": "CallCodeAgentTool",
                            "args": {"instruction": "Implement greeting"},
                            "id": "code",
                            "type": "tool_call",
                        },
                    ],
                )
            return AIMessage(content="Delegated greeting implementation")

    models = []
    code_models = []
    for attempt in range(1, 3):
        passed = attempt == passes_on
        models.extend(
            [
                SupervisorModel(""),
                token_counter,
                FakeModel(
                    json.dumps(
                        {
                            "passed": passed,
                            "reason": "Verified" if passed else "Demo still fails",
                            "checks": [
                                {"name": "Greeting", "passed": passed, "detail": "Reviewed"}
                            ],
                            "recommended_next_instruction": "" if passed else "Fix demo",
                        }
                    )
                ),
                token_counter,
            ]
        )
        code_models.append(FakeModel(f"Code attempt {attempt}"))
        if passed:
            break
    remaining = iter(models)
    monkeypatch.setattr(nodes, "create_model", lambda: next(remaining))
    remaining_code = iter(code_models)
    monkeypatch.setattr(code_agent, "create_model", lambda: next(remaining_code))
    chunks = list(
        build_workflow().stream(
            {"task": "Create greeting", "runtime": state, "max_attempts": 2},
            stream_mode="updates",
        )
    )
    stage_names = [next(iter(chunk)) for chunk in chunks]
    attempts = passes_on or 2
    assert stage_names == ["planner", "context_monitor", "verifier", "context_monitor"] * (
        attempts
    ) + ["final"]
    answer = chunks[-1]["final"]["final_answer"]
    assert f"Status: {'PASSED' if passes_on else 'FAILED'}" in answer
    assert f"Code attempt {attempts}" in answer
    assert f"{attempts}/2" in answer
    assert next(remaining, None) is None
    if passes_on is None:
        assert "Demo still fails" in answer
        assert "Fix demo" in answer


def test_stage2_prompts_include_requested_rules():
    assert "Prefer TDD" in stage2.PLANNER_PROMPT
    assert "cross-platform Python" in stage2.PLANNER_PROMPT
    assert "TodoUpdateTool" in stage2.ACTOR_PROMPT
    assert "read-only tools" in stage2.VERIFIER_PROMPT
    assert "recommended_next_instruction" in stage2.VERIFIER_PROMPT
    assert "passed" in stage2.FINAL_PROMPT
