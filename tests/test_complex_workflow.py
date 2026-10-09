import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from mokioclaw.agents import code_agent
from mokioclaw.core import agent
from mokioclaw.graph import nodes
from mokioclaw.graph.workflow import build_complex_workflow, build_workflow
from mokioclaw.prompts.stage3 import PLANNER_PROMPT, VERIFIER_PROMPT
from mokioclaw.prompts.stage4 import CONTEXT_COMPRESSION_PROMPT


class WorkflowModel:
    def __init__(self, *, passed_on, oversized_monitors):
        self.passed_on = passed_on
        self.oversized_monitors = oversized_monitors
        self.verifications = 0
        self.monitors = 0
        self.compressions = 0
        self.compression_inputs = []
        self.planner_inputs = []
        self.verifier_inputs = []

    def bind_tools(self, tools):
        return self

    def get_num_tokens_from_messages(self, messages):
        memory = json.loads(messages[-1].content)
        if memory["working_memory"]["node"] == "context_monitor":
            self.monitors += 1
            return 500000 if self.monitors in self.oversized_monitors else 100
        return 100

    def invoke(self, messages):
        prompt = messages[0].content
        if prompt == PLANNER_PROMPT:
            if len(messages) > 2:
                return AIMessage(content="Work delegated")
            self.planner_inputs.append(json.loads(messages[1].content))
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "TodoWriteTool",
                        "id": "plan",
                        "type": "tool_call",
                        "args": {
                            "plan_summary": "Complete then verify",
                            "todos": [
                                {
                                    "id": "task",
                                    "content": "Complete task",
                                    "status": "pending",
                                    "note": "",
                                }
                            ],
                            "acceptance_criteria": ["Task complete"],
                            "verification_commands": [],
                        },
                    },
                    {
                        "name": "CallCodeAgentTool",
                        "id": "implement",
                        "type": "tool_call",
                        "args": {"instruction": "Complete task"},
                    },
                ],
            )
        if prompt == VERIFIER_PROMPT:
            self.verifier_inputs.append(json.loads(messages[1].content))
            self.verifications += 1
            passed = self.verifications == self.passed_on
            return AIMessage(
                content=json.dumps(
                    {
                        "passed": passed,
                        "reason": "Complete" if passed else "Needs repair",
                        "checks": [{"name": "Task", "passed": passed, "detail": "Reviewed"}],
                        "recommended_next_instruction": "" if passed else "Repair missing work",
                    }
                )
            )
        assert prompt == CONTEXT_COMPRESSION_PROMPT
        self.compressions += 1
        self.compression_inputs.append(json.loads(messages[1].content))
        return AIMessage(
            content=json.dumps(
                {
                    "summary": f"Resumable context {self.compressions}",
                    "active_goal": "Complete task",
                    "completed_work": ["Implementation attempted"],
                    "open_todos": ["Verify task"],
                    "important_files": [],
                    "tool_findings": [],
                    "sources": [],
                    "next_steps": ["Resume scheduled node"],
                    "risks": [],
                }
            )
        )


def install_model(monkeypatch, *, passed_on, oversized_monitors):
    model = WorkflowModel(passed_on=passed_on, oversized_monitors=oversized_monitors)
    monkeypatch.setattr(nodes, "create_model", lambda: model)
    # The specialist has a separate prompt and no further work to execute in this routing test.
    monkeypatch.setattr(code_agent, "create_model", lambda: SpecialistModel())
    return model


class SpecialistModel:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return AIMessage(content="Implementation attempted")


@pytest.mark.parametrize(
    "oversized,passed_on,max_attempts,extra_stages",
    [
        (set(), 1, 2, []),
        ({1}, 1, 2, [(1, "context_compressor")]),
        ({2}, 2, 2, [(3, "context_compressor")]),
        ({1, 2}, 2, 2, [(1, "context_compressor"), (3, "context_compressor")]),
        ({2}, None, 1, [(3, "context_compressor")]),
        ({2}, 1, 2, []),  # Passed verification takes priority over oversized context.
    ],
)
def test_complex_workflow_routes_and_preserves_retry_limit(
    state, monkeypatch, oversized, passed_on, max_attempts, extra_stages
):
    model = install_model(monkeypatch, passed_on=passed_on, oversized_monitors=oversized)
    graph = build_complex_workflow()
    chunks = list(
        graph.stream(
            {
                "runtime": state,
                "task": "Complete task",
                "max_attempts": max_attempts,
                "messages": [HumanMessage(content="Original instruction", id="original")],
            },
            stream_mode=["updates", "values"],
            config={"recursion_limit": 6 * max_attempts + 2},
        )
    )
    stages = [next(iter(value)) for mode, value in chunks if mode == "updates"]
    expected = ["planner", "context_monitor", "verifier", "context_monitor"] * (
        passed_on or max_attempts
    )
    for index, stage in reversed(extra_stages):
        expected.insert(index + 1, stage)
    assert stages == expected + ["final"]
    result = [value for mode, value in chunks if mode == "values"][-1]
    assert result["attempts"] == model.verifications == (passed_on or max_attempts)
    assert result["passed"] is (passed_on is not None)
    assert "Status: " + ("PASSED" if passed_on else "FAILED") in result["final_answer"]
    assert model.compressions == len(extra_stages)
    if extra_stages:
        assert not any(message.id == "original" for message in result["messages"])
        assert len(result["compression_events"]) == len(extra_stages)
        assert (state.workspace / "HISTORY_SUMMARY.md").read_text(encoding="utf-8") == result[
            "history_summary"
        ]
        for payload in model.compression_inputs:
            assert payload["memory"]["working_memory"]["task"] == "Complete task"
        if 1 in oversized:
            assert (
                "Resumable context"
                in model.verifier_inputs[0]["memory"]["history_summary_store"]["context_summary"]
            )
        if 2 in oversized and passed_on == 2:
            assert (
                "Resumable context"
                in model.planner_inputs[1]["memory"]["history_summary_store"]["context_summary"]
            )
    else:
        assert result["messages"][0].id == "original"


def test_agent_budget_allows_both_compressions_on_every_attempt(state, monkeypatch):
    model = install_model(monkeypatch, passed_on=None, oversized_monitors={1, 2, 3, 4})
    events = list(agent.run_agent("Complete task", state, max_attempts=2))
    assert model.compressions == 4
    assert model.verifications == 2
    assert events[-1]["node"] == "final"
    assert events[-1]["data"]["attempts"] == 2
    assert events[-1]["data"]["passed"] is False
    compressions = [e for e in events if e["node"] == "context_compressor"]
    assert [event["attempt"] for event in compressions] == [1, 1, 2, 2]


@pytest.mark.parametrize("destination", ["verifier", "planner", "final"])
def test_compressor_route_uses_scheduled_destination(destination):
    assert nodes.context_compressor_route({"context_next_node": destination}) == destination


def test_compressor_route_defaults_to_verifier():
    assert nodes.context_compressor_route({}) == "verifier"


def test_existing_workflow_entry_point_builds_complex_graph():
    assert set(build_workflow().nodes) == set(build_complex_workflow().nodes)
    assert "context_monitor" in build_workflow().nodes
    assert "context_compressor" in build_workflow().nodes
