import json
from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from mokioclaw.agents import code_agent
from mokioclaw.graph import nodes
from mokioclaw.graph.memory import format_layered_memory_for_prompt


class Model:
    def __init__(self, node):
        self.node = node
        self.histories = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.histories.append(list(messages))
        if self.node == "planner" and len(messages) == 2:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "TodoWriteTool",
                        "id": "plan",
                        "type": "tool_call",
                        "args": {
                            "plan_summary": "Finish task",
                            "todos": [
                                {"id": "task", "content": "Finish", "status": "pending", "note": ""}
                            ],
                            "acceptance_criteria": ["Task complete"],
                            "verification_commands": [],
                        },
                    }
                ],
            )
        if self.node == "verifier":
            return AIMessage(
                content=json.dumps(
                    {
                        "passed": True,
                        "reason": "Complete",
                        "checks": [],
                        "recommended_next_instruction": "",
                    }
                )
            )
        return AIMessage(content="Task complete")


@pytest.mark.parametrize("node", ["planner", "codeAgent", "verifier"])
def test_node_input_and_event_include_current_layered_memory(state, monkeypatch, node):
    (state.workspace / "NOTEPAD.md").write_text("决定：使用 UTF-8", encoding="utf-8")
    (state.workspace / "HISTORY_SUMMARY.md").write_text("Prior progress", encoding="utf-8")
    graph_state = {
        "runtime": state,
        "task": "Finish task",
        "todos": [{"id": "task", "content": "Finish", "status": "pending", "note": ""}],
        "messages": [HumanMessage(content="Continue task", id="original")],
        "context_summary": "Resume compressed work",
        "memory_snapshot": {"stale": "Must rebuild"},
        "session_id": "session-1",
        "session_turn": 2,
    }
    original = deepcopy(graph_state)
    model = Model(node)
    events = []

    def writer(event):
        events.append(deepcopy(event))
        if event.get("type") == "memory":
            event["memory"]["rules"]["rules"].clear()
            event["memory"]["working_memory"]["todos"][0]["status"] = "blocked"

    if node == "codeAgent":
        monkeypatch.setattr(code_agent, "create_model", lambda: model)
        result = code_agent.run_code_agent(graph_state, "Implement", writer=writer)
    else:
        monkeypatch.setattr(nodes, "create_model", lambda: model)
        monkeypatch.setattr(nodes, "get_stream_writer", lambda: writer)
        result = getattr(nodes, f"{node}_node")(graph_state)
    context = json.loads(model.histories[0][1].content)
    memory = context["memory"]
    assert memory["working_memory"]["node"] == node
    assert memory["working_memory"]["task"] == "Finish task"
    assert memory["working_memory"]["session_id"] == "session-1"
    assert memory["working_memory"]["session_turn"] == 2
    assert memory["working_memory"]["todos"][0]["status"] == "pending"
    assert memory["rules"]["rules"]
    history = memory["history_summary_store"]
    assert history["notepad"] == "决定：使用 UTF-8"
    assert history["history_summary"] == "Prior progress"
    assert history["context_summary"] == "Resume compressed work"
    assert format_layered_memory_for_prompt(memory) in model.histories[0][1].content
    assert result["memory_snapshot"] == memory
    assert events[0] == {"type": "memory", "node": node, "memory": memory}
    assert events[1].get("type", events[1].get("event")) == "model_start"
    assert graph_state == original
