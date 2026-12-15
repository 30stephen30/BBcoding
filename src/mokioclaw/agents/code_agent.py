"""Workspace implementation specialist with explicit, durable todo progress."""

import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool

from mokioclaw.core.state import RuntimeState
from mokioclaw.graph.context import DEFAULT_CONTEXT_TOKEN_LIMIT, fit_messages
from mokioclaw.graph.memory import build_layered_memory, format_input_with_memory, memory_event
from mokioclaw.graph.state import LayeredMemory
from mokioclaw.providers import create_model
from mokioclaw.tools.file_tools import FileWriteTool
from mokioclaw.tools.glob_tool import GlobTool
from mokioclaw.tools.notepad_tools import NotepadAppendTool, NotepadReadTool
from mokioclaw.tools.registry import build_tools
from mokioclaw.tools.todo_tools import TodoStatus, TodoUpdateTool

TODOS_PATH = ".mokioclaw/todos.json"

CODE_AGENT_PROMPT = """You are codeAgent, a focused implementation specialist.

You implement the planner's instruction inside the workspace using file and
shell tools.

Rules:
- You must update todo progress explicitly.
- Before starting a todo, call TodoUpdateTool with status "in_progress".
- After finishing that todo, call TodoUpdateTool with status "completed".
- If a todo is impossible, call TodoUpdateTool with status "blocked" and explain.
- Use GlobTool to discover project structure instead of listing files with BashTool.
- Use FileWriteTool for new files.
- Use FileReadTool (optionally with line_numbers=True) before editing existing files.
- Use FileEditTool for focused edits.
- Use BashTool for non-interactive checks.
- Use NotepadAppendTool to record durable findings, decisions, important files,
  blockers, and next-step context that should survive compression.
- Use NotepadReadTool when you need to recover prior notes.
- BashTool already runs inside the workspace. Use relative paths, never "cd /workspace".
- Incorporate research notes and source URLs when the task asks for researched content.
- End with a concise summary of files changed and checks run.
"""


def build_memory_snapshot(state: Mapping[str, Any]) -> LayeredMemory:
    """Build current runtime memory for the implementation specialist."""
    return build_layered_memory(state, node="codeAgent")


def _code_agent_input(state: Mapping[str, Any], instruction: str, memory: LayeredMemory) -> str:
    return format_input_with_memory(
        {
            "task": state.get("task", ""),
            "instruction": instruction,
            "workspace": str(state["runtime"].workspace),
            "session_context": state.get("session_context", state.get("session", {})),
            "plan_summary": state.get("plan_summary", ""),
            "todos": state.get("todos", []),
            "research_notes": state.get("research_notes", ""),
            "sources": state.get("sources", []),
            "last_error": state.get("last_error", ""),
        },
        memory,
    )


def persist_todos(runtime: RuntimeState, todos: list[dict]) -> None:
    """Persist the current todo list inside the workspace after every successful update."""
    FileWriteTool(runtime).run(TODOS_PATH, json.dumps(todos, ensure_ascii=False, indent=2))


def run_code_agent(
    state: Mapping[str, Any],
    instruction: str,
    *,
    writer: Callable[[dict], None] | None = None,
    max_loops: int = 10,
) -> dict:
    """Execute a planner instruction, returning progress, messages and streamed tool events.

    The input state is not mutated. Todo updates are saved before becoming
    successful tool observations, and tools run sequentially in model call order.
    """
    if max_loops < 1:
        raise ValueError("max_loops must be >= 1")
    runtime = state["runtime"]
    todos = deepcopy(state.get("todos", []))

    def update_todo(id: str, status: TodoStatus, note: str | None = None) -> dict:
        """Update todo progress and persist it; include a note explaining any blocker."""
        candidate = deepcopy(todos)
        updated = TodoUpdateTool(candidate).run(id, status, note)
        persist_todos(runtime, candidate)
        todos[:] = candidate
        return updated

    tools = build_tools(runtime) + [
        StructuredTool.from_function(
            func=function,
            name=name,
            handle_tool_error=True,
            handle_validation_error="Invalid tool arguments. Check the tool schema and retry.",
        )
        for name, function in [
            ("GlobTool", GlobTool(runtime).run),
            ("TodoUpdateTool", update_todo),
            ("NotepadAppendTool", NotepadAppendTool(runtime).run),
            ("NotepadReadTool", NotepadReadTool(runtime).run),
        ]
    ] + list(state.get("mcp_tools") or [])
    tools_by_name = {tool.name: tool for tool in tools}
    agent = create_model().bind_tools(tools)
    memory = build_memory_snapshot(state)
    if writer is not None:
        writer(memory_event(memory, node="codeAgent"))
    messages: list[BaseMessage] = [
        SystemMessage(content=CODE_AGENT_PROMPT),
        HumanMessage(content=_code_agent_input({**state, "todos": todos}, instruction, memory)),
    ]
    tool_events: list[dict] = []
    summary = f"Code agent did not finish within {max_loops} model steps."

    def emit(event: dict) -> None:
        tool_events.append(event)
        if writer is not None:
            writer(event)

    for step in range(1, max_loops + 1):
        messages[:] = fit_messages(
            agent,
            messages,
            token_limit=state.get("context_token_limit", DEFAULT_CONTEXT_TOKEN_LIMIT),
        )
        if writer is not None:
            writer(
                {
                    "type": "model_start",
                    "node": "codeAgent",
                    "step": step,
                    "max_loops": max_loops,
                    "message_count": len(messages),
                    "messages": list(messages),
                }
            )
        response = agent.invoke(messages)
        messages.append(response)
        if writer is not None:
            writer(
                {"type": "model_response", "node": "codeAgent", "step": step, "message": response}
            )
        if response.invalid_tool_calls:
            raise ValueError("Code agent returned invalid tool-call arguments")
        if not response.tool_calls:
            summary = response.text.strip() or "Code agent returned no summary."
            if writer is not None:
                writer({"type": "final", "node": "codeAgent", "step": step, "summary": summary})
            break
        for action_index, call in enumerate(response.tool_calls, start=1):
            metadata = {
                "node": "codeAgent",
                "step": step,
                "tool": call["name"],
                "tool_call_id": call["id"],
                "action_index": action_index,
                "action_count": len(response.tool_calls),
            }
            emit({"type": "tool_call", **metadata, "args": call["args"]})
            try:
                tool = tools_by_name.get(call["name"])
                if tool is None:
                    raise ValueError(f"Unknown tool: {call['name']}")
                observation = tool.invoke(call)
            except Exception as exc:
                observation = ToolMessage(
                    content=f"Tool failed: {type(exc).__name__}: {exc}",
                    name=call["name"],
                    tool_call_id=call["id"],
                    status="error",
                )
            messages.append(observation)
            output = observation.content
            if isinstance(output, str):
                try:
                    output = json.loads(output)
                except ValueError:
                    pass
            emit(
                {
                    "type": "tool_result",
                    **metadata,
                    "tool_status": observation.status,
                    "result": output,
                }
            )
    else:
        if writer is not None:
            writer({"type": "loop_limit", "node": "codeAgent", "step": max_loops})
    return {
        "ok": True,
        "summary": summary,
        "todos": todos,
        "messages": messages,
        "tool_events": tool_events,
        "memory_snapshot": memory,
    }
