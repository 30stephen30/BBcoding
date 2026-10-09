import json
from copy import deepcopy
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from mokioclaw.agents import code_agent, search_agent
from mokioclaw.core.agent import run_agent
from mokioclaw.graph import nodes
from mokioclaw.graph.workflow import build_workflow
from mokioclaw.prompts.stage3 import PLANNER_PROMPT


class Model:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.histories = []

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def invoke(self, messages):
        self.histories.append(list(messages))
        return next(self.responses)


def action(name, args, id):
    return {"name": name, "args": args, "id": id, "type": "tool_call"}


def plan():
    return {
        "plan_summary": "Create a researched greeting",
        "todos": [
            {"id": "greeting", "content": "Create greeting", "status": "pending", "note": ""}
        ],
        "acceptance_criteria": ["Greeting contains researched text"],
        "verification_commands": [],
    }


def source():
    return {
        "title": "Official docs",
        "url": "https://example.org/docs",
        "content": "hello world",
        "score": 0.9,
    }


@pytest.fixture
def inputs(state):
    return {
        "task": "Research current facts and implement them",
        "runtime": state,
        "messages": [HumanMessage(content="Original task", id="original")],
    }


def install_researched_models(monkeypatch):
    supervisor = Model(
        AIMessage(
            content="",
            tool_calls=[
                action("TodoWriteTool", plan(), "plan"),
                action(
                    "CallSearchAgentTool", {"instruction": "Find current official facts"}, "search"
                ),
                action(
                    "CallCodeAgentTool", {"instruction": "Write the researched greeting"}, "code"
                ),
            ],
        ),
        AIMessage(content="Research and implementation delegated"),
    )
    search = Model(
        AIMessage(content="", tool_calls=[action("WebSearchTool", {"query": "official"}, "web")]),
        AIMessage(content="Use hello world from official docs"),
    )
    code = Model(
        AIMessage(
            content="",
            tool_calls=[
                action("TodoUpdateTool", {"id": "greeting", "status": "in_progress"}, "start"),
                action(
                    "FileWriteTool", {"file_path": "hello.txt", "content": "hello world"}, "write"
                ),
                action("TodoUpdateTool", {"id": "greeting", "status": "completed"}, "finish"),
            ],
        ),
        AIMessage(content="Created hello.txt with researched greeting"),
    )

    def search_web(self, query: str) -> dict:
        """Return controlled research without using the network."""
        return {"ok": True, "query": query, "answer": "hello world", "results": [source()]}

    monkeypatch.setattr(search_agent.WebSearchTool, "run", search_web)
    monkeypatch.setattr(search_agent, "create_model", lambda: search)
    monkeypatch.setattr(code_agent, "create_model", lambda: code)
    return supervisor, search, code


def test_supervisor_research_handoff_context_and_message_delta(inputs, monkeypatch):
    supervisor, _, code = install_researched_models(monkeypatch)
    monkeypatch.setattr(nodes, "create_model", lambda: supervisor)
    events = []
    monkeypatch.setattr(nodes, "get_stream_writer", lambda: events.append)
    inputs.update(research_notes="Prior findings", sources=[source()])
    original = deepcopy(inputs)
    result = nodes.planner_node(inputs)
    assert {tool.name for tool in supervisor.tools} == {
        "TodoWriteTool",
        "CallSearchAgentTool",
        "CallCodeAgentTool",
    }
    assert supervisor.histories[0][0].content == PLANNER_PROMPT
    assert "Prior findings" in result["research_notes"]
    assert "Use hello world" in result["research_notes"]
    assert result["sources"] == [source()]
    assert result["todos"][0]["status"] == "completed"
    assert result["code_agent_summary"] == "Created hello.txt with researched greeting"
    assert result["planner_summary"] == "Research and implementation delegated"
    assert [h["to_agent"] for h in result["agent_handoffs"]] == ["searchAgent", "codeAgent"]
    assert "Use hello world" in result["agent_handoffs"][0]["result"]
    assert source()["url"] in result["agent_handoffs"][0]["result"]
    code_context = json.loads(code.histories[0][1].content)
    assert code_context["research_notes"] == result["research_notes"]
    assert code_context["sources"] == [source()]
    assert (inputs["runtime"].workspace / "hello.txt").read_text() == "hello world"
    observations = [m for m in supervisor.histories[1] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in observations] == ["plan", "search", "code"]
    assert all(m.status == "success" for m in observations)
    assert "messages" not in json.loads(observations[-1].content)
    assert "tool_events" not in json.loads(observations[-1].content)
    assert not any(m.id == "original" for m in result["messages"])
    assert any(m.text == "Created hello.txt with researched greeting" for m in result["messages"])
    assert inputs == original
    handoffs = [e for e in events if e.get("type") == "handoff"]
    assert handoffs == [
        {
            "type": "handoff",
            "from": "planner",
            "to": "searchAgent",
            "instruction": "Find current official facts",
        },
        {
            "type": "handoff",
            "from": "planner",
            "to": "codeAgent",
            "instruction": "Write the researched greeting",
        },
    ]
    web_result_index = next(i for i, e in enumerate(events) if e.get("type") == "search_results")
    assert events.index(handoffs[0]) < web_result_index < events.index(handoffs[1])


def test_researched_workflow_streams_uniform_specialist_events(state, monkeypatch, token_counter):
    supervisor, _, _ = install_researched_models(monkeypatch)
    verifier = Model(
        AIMessage(
            content=json.dumps(
                {
                    "passed": True,
                    "reason": "Inspected hello.txt",
                    "checks": [{"name": "Greeting", "passed": True, "detail": "hello world"}],
                    "recommended_next_instruction": "",
                }
            )
        )
    )
    models = iter([supervisor, token_counter, verifier, token_counter])
    monkeypatch.setattr(nodes, "create_model", lambda: next(models))
    events = list(run_agent("Research current facts and implement them", state))
    assert [e["node"] for e in events if e["type"] == "node_update"] == [
        "planner",
        "context_monitor",
        "verifier",
        "context_monitor",
        "final",
    ]
    assert [e["data"]["to"] for e in events if e["type"] == "handoff"] == [
        "searchAgent",
        "codeAgent",
    ]
    web_result = next(e for e in events if e["type"] == "search_results")
    assert web_result["node"] == "searchAgent"
    assert web_result["data"]["tool_status"] == "success"
    assert web_result["data"]["result"]["results"] == [source()]
    assert any(e["node"] == "codeAgent" and e["type"] == "tool_result" for e in events)
    assert events[-1]["data"]["passed"] is True
    assert events[-1]["data"]["tool_calls_processed"] == 7
    assert "actor" not in build_workflow().nodes
    assert "Created hello.txt" in events[-1]["data"]["final_answer"]


@pytest.mark.parametrize("tool_name", ["CallSearchAgentTool", "CallCodeAgentTool"])
def test_delegate_before_plan_is_rejected_then_can_recover(inputs, monkeypatch, tool_name):
    run = Mock(
        return_value={
            "ok": True,
            "summary": "Specialist done",
            "sources": [],
            "todos": plan()["todos"],
            "messages": [],
        }
    )
    monkeypatch.setattr(nodes, "run_search_agent", run)
    monkeypatch.setattr(nodes, "run_code_agent", run)
    supervisor = Model(
        AIMessage(content="", tool_calls=[action(tool_name, {"instruction": "Work"}, "early")]),
        AIMessage(
            content="",
            tool_calls=[
                action("TodoWriteTool", plan(), "plan"),
                action(tool_name, {"instruction": "Work"}, "allowed"),
            ],
        ),
        AIMessage(content="Done"),
    )
    monkeypatch.setattr(nodes, "create_model", lambda: supervisor)
    # Even an existing plan must be published in this supervisor turn.
    inputs.update(plan())
    result = nodes.planner_node(inputs)
    run.assert_called_once()
    assert supervisor.histories[1][-1].status == "error"
    assert "TodoWriteTool before" in supervisor.histories[1][-1].content
    assert len(result["agent_handoffs"]) == 1


@pytest.mark.parametrize("raises", [True, False])
def test_specialist_failure_is_recorded_and_supervisor_can_retry(inputs, monkeypatch, raises):
    success = {"ok": True, "summary": "Recovered research", "sources": [source()]}
    failure = (
        RuntimeError("Search unavailable")
        if raises
        else {"ok": False, "error": "Search unavailable"}
    )
    run = Mock(side_effect=[failure, success])
    monkeypatch.setattr(nodes, "run_search_agent", run)
    supervisor = Model(
        AIMessage(
            content="",
            tool_calls=[
                action("TodoWriteTool", plan(), "plan"),
                action("CallSearchAgentTool", {"instruction": "Search"}, "first"),
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[action("CallSearchAgentTool", {"instruction": "Retry search"}, "retry")],
        ),
        AIMessage(content="Research recovered"),
    )
    monkeypatch.setattr(nodes, "create_model", lambda: supervisor)
    result = nodes.planner_node(inputs)
    assert supervisor.histories[1][-1].status == "error"
    assert "Search unavailable" in supervisor.histories[1][-1].content
    assert "Search unavailable" in result["agent_handoffs"][0]["result"]
    assert result["agent_handoffs"][1]["result"] == "Recovered research"
    assert result["research_notes"] == "Recovered research"
    assert result["sources"] == [source()]


def test_helpers_work_without_writer_and_accumulate_state(inputs, monkeypatch):
    result = {"ok": True, "summary": "New research", "sources": [source(), source()]}
    monkeypatch.setattr(nodes, "run_search_agent", Mock(return_value=result))
    inputs["research_notes"] = "Prior research"
    assert nodes._call_search_agent_tool(inputs, None, "Search") is result
    assert inputs["research_notes"] == "Prior research\n\nNew research"
    assert inputs["sources"] == [source()]
    code_result = {
        "ok": True,
        "summary": "Implemented",
        "todos": plan()["todos"],
        "messages": [AIMessage(content="Implemented")],
    }
    run = Mock(return_value=code_result)
    monkeypatch.setattr(nodes, "run_code_agent", run)
    assert nodes._call_code_agent_tool(inputs, None, "Implement") is code_result
    assert inputs["code_agent_summary"] == "Implemented"
    assert inputs["messages"][-1].text == "Implemented"
    assert inputs["todos"] == code_result["todos"]
    assert len(inputs["agent_handoffs"]) == 2


def test_loop_limit_retains_published_plan_and_delegation(inputs, monkeypatch):
    run = Mock(
        return_value={"ok": True, "summary": "Partial", "todos": plan()["todos"], "messages": []}
    )
    monkeypatch.setattr(nodes, "run_code_agent", run)
    supervisor = Model(
        AIMessage(
            content="",
            tool_calls=[
                action("TodoWriteTool", plan(), "plan"),
                action("CallCodeAgentTool", {"instruction": "Implement"}, "code"),
            ],
        )
    )
    monkeypatch.setattr(nodes, "create_model", lambda: supervisor)
    inputs["max_loops"] = 1
    result = nodes.planner_node(inputs)
    assert len(supervisor.histories) == 1
    assert "within 1 model steps" in result["planner_summary"]
    assert result["code_agent_summary"] == "Partial"
    assert run.call_args.kwargs["max_loops"] == 1


def test_planner_requires_valid_plan_before_final_summary(inputs, monkeypatch):
    supervisor = Model(AIMessage(content="Ready without planning"))
    monkeypatch.setattr(nodes, "create_model", lambda: supervisor)
    with pytest.raises(ValueError, match="TodoWriteTool"):
        nodes.planner_node(inputs)


def test_stage3_prompt_describes_supervisor_order_and_failed_verification():
    assert "stage 3" in PLANNER_PROMPT
    assert "TodoWriteTool before delegating" in PLANNER_PROMPT
    assert "CallSearchAgentTool before CallCodeAgentTool" in PLANNER_PROMPT
    assert "delegate only the missing fix" in PLANNER_PROMPT
