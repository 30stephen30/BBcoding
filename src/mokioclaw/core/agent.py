"""Adapt LangGraph streams into events consumed by the CLI or other frontends."""

import json
from collections.abc import Iterator
from typing import Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from mokioclaw.graph.context import DEFAULT_CONTEXT_TOKEN_LIMIT
from mokioclaw.graph.workflow import build_workflow

from .state import RuntimeState


class AgentEvent(TypedDict):
    type: str
    node: str
    attempt: int
    step: int | None
    data: dict[str, Any]


def _serialize(value: Any) -> Any:
    """Copy observable message fields; retain original provider metadata in the graph."""
    if isinstance(value, BaseMessage):
        result = {"type": type(value).__name__, "role": value.type, "content": value.text}
        if isinstance(value, AIMessage):
            result.update(
                tool_calls=value.tool_calls,
                invalid_tool_calls=value.invalid_tool_calls,
                token_usage=value.usage_metadata,
            )
        if isinstance(value, ToolMessage):
            result.update(tool_call_id=value.tool_call_id, tool_status=value.status)
        return _serialize(result)
    if isinstance(value, dict):
        return {key: _serialize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize(item) for item in value]
    return value


def _tool_output(content: Any) -> Any:
    if isinstance(content, str):
        try:
            decoded = json.loads(content)
            if isinstance(decoded, (dict, list)):
                return decoded
        except ValueError:
            pass
    return content


def run_agent(
    task: str,
    state: RuntimeState,
    max_attempts: int = 3,
    *,
    max_loops: int = 10,
    context_token_limit: int = DEFAULT_CONTEXT_TOKEN_LIMIT,
) -> Iterator[AgentEvent]:
    """Stream uniform events; attempt limits count verifier runs, not model turns."""
    if not task.strip():
        raise ValueError("Task must not be empty")
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if max_loops < 1:
        raise ValueError("max_loops must be >= 1")
    if context_token_limit < 1:
        raise ValueError("context_token_limit must be >= 1")
    inputs = {
        "task": task,
        "runtime": state,
        "messages": [],
        "attempts": 0,
        "max_attempts": max_attempts,
        "max_loops": max_loops,
        "context_token_limit": context_token_limit,
    }
    yield {
        "type": "start",
        "node": "workflow",
        "attempt": 1,
        "step": None,
        "data": {
            "task": task,
            "workspace": str(state.workspace),
            "max_attempts": max_attempts,
            "max_loops": max_loops,
            "context_token_limit": context_token_limit,
        },
    }
    attempts = 0
    passed = False
    last_node = "planner"
    finished = False
    tools_by_call: dict[tuple[str, str], str] = {}
    tool_count = 0
    try:
        workflow = build_workflow()
        # Each attempt visits planner/verifier, two monitors and up to two compressors.
        for mode, chunk in workflow.stream(
            inputs,
            stream_mode=["updates", "custom"],
            config={"recursion_limit": 6 * max_attempts + 2},
        ):
            if mode == "updates":
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        raise RuntimeError("Workflow interrupted before producing a final answer")
                    last_node = node
                    if node == "verifier":
                        attempts = update["attempts"]
                        passed = update["passed"]
                    data = _serialize(update)
                    if node == "final":
                        finished = bool(data.get("final_answer"))
                        data.update(
                            passed=passed, attempts=attempts, tool_calls_processed=tool_count
                        )
                    after_verification = node in {"context_monitor", "context_compressor"} and (
                        update.get("context_next_node") in {"planner", "final"}
                    )
                    yield {
                        "type": "node_update",
                        "node": node,
                        "attempt": (
                            attempts
                            if node in {"verifier", "final"} or after_verification
                            else attempts + 1
                        ),
                        "step": None,
                        "data": data,
                    }
            elif mode == "custom":
                node = chunk.get("node", chunk.get("from", "planner"))
                last_node = node
                event_type = chunk.get("event", chunk.get("type"))
                data = _serialize(
                    {
                        key: value
                        for key, value in chunk.items()
                        if key not in {"node", "event", "type", "step"}
                    }
                )
                if event_type == "tool_call":
                    event_type = "tool_start"
                    data = {
                        "tool_call": {
                            "name": chunk["tool"],
                            "id": chunk["tool_call_id"],
                            "args": _serialize(chunk["args"]),
                            "type": "tool_call",
                        },
                        "action_index": chunk.get("action_index", 1),
                        "action_count": chunk.get("action_count", 1),
                    }
                if event_type == "tool_start":
                    call = data["tool_call"]
                    tools_by_call[node, call["id"]] = call["name"]
                elif event_type in {"tool_result", "search_results"}:
                    if "message" in chunk:
                        message = chunk["message"]
                        name = tools_by_call.pop(
                            (node, message.tool_call_id), message.name or "Unknown"
                        )
                        output = _tool_output(message.content)
                        data = {
                            "tool": name,
                            "tool_call_id": message.tool_call_id,
                            "tool_status": message.status,
                            "result": _serialize(output),
                        }
                    else:
                        name = tools_by_call.pop((node, chunk["tool_call_id"]), chunk["tool"])
                        output = chunk["result"]
                        data["tool"] = name
                        if "tool_status" not in data:
                            data["tool_status"] = (
                                "success"
                                if isinstance(output, dict) and output.get("ok")
                                else "error"
                            )
                    tool_count += 1
                    if name == "BashTool" and isinstance(output, dict):
                        data["command_status"] = (
                            "timed_out"
                            if output.get("timed_out")
                            else "success"
                            if output.get("exit_code") == 0
                            else "failed"
                        )
                yield {
                    "type": event_type,
                    "node": node,
                    "attempt": attempts + 1,
                    "step": chunk.get("step"),
                    "data": data,
                }
        if not finished:
            raise RuntimeError("Workflow ended without a final answer")
    except Exception as exc:
        yield {
            "type": "error",
            "node": last_node,
            "attempt": attempts + 1,
            "step": None,
            "data": {"error": f"{type(exc).__name__}: {exc}"},
        }
        raise
