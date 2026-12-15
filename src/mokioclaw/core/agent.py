"""Adapt LangGraph streams into events consumed by the CLI or other frontends."""

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.graph.message import add_messages

from mokioclaw.graph.context import DEFAULT_CONTEXT_TOKEN_LIMIT
from mokioclaw.graph.workflow import (
    build_complex_workflow,
    build_entry_workflow,
    build_workflow,
)
from mokioclaw.mcp import MCPToolManager

from .checkpoint import CheckpointManager
from .session import (
    append_assistant_turn,
    append_user_turn,
    build_session_context,
    load_or_create_session,
    save_session,
)
from .state import RuntimeState, create_runtime
from .trace import TraceRecorder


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


def _custom_event_needs_checkpoint(event: dict) -> bool:
    """Persist after observable actions that may change files or coordination state."""
    return event.get("type", event.get("event")) in {
        "tool_result", "handoff", "approval_decision", "todo_update", "search_results",
    }


def _merge_graph_update(current_state: dict, update: dict) -> None:
    for key, value in update.items():
        current_state[key] = (
            add_messages(current_state.get("messages", []), value)
            if key == "messages" else value
        )


def stream_agent_events(
    task,
    *,
    workspace,
    max_attempts=3,
    approval_mode="inline",
    approval_handler=None,
    checkpoint_mode="light",
    resume_workspace=None,
    trace_mode="on",
    sandbox_mode="local",
    sandbox_image="python:3.11-slim",
    mcp_config=None,
):
    """Stream raw workflow events with approvals, checkpoints and durable tracing.

    KeyboardInterrupt propagates after persisting recovery state. Closing the
    generator also finalizes an interrupted run without swallowing its signal.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if resume_workspace is None and not task.strip():
        raise ValueError("Task must not be empty")
    runtime = create_runtime(
        workspace, approval_mode=approval_mode, approval_handler=approval_handler,
        checkpoint_mode=checkpoint_mode, resume_from=resume_workspace, trace_mode=trace_mode,
        sandbox_mode=sandbox_mode, sandbox_image=sandbox_image, mcp_config=mcp_config,
    )
    manager = CheckpointManager(runtime, task=task)
    trace = TraceRecorder(runtime, task=task)
    resume_event = None
    if runtime.resume_from is not None:
        inputs, resume_event = manager.load_resume_inputs(runtime, task or None, max_attempts)
    else:
        inputs = {"task": task, "runtime": runtime, "messages": [],
                  "attempts": 0, "max_attempts": max_attempts}
    inputs.setdefault("max_loops", 10)
    inputs.setdefault("context_token_limit", DEFAULT_CONTEXT_TOKEN_LIMIT)
    current_state = dict(inputs)
    latest_node = "start"
    status = "interrupted"
    trace.start(inputs, resumed=resume_event is not None, resume_event=resume_event)

    def save_checkpoint(*, status, event=None):
        saved = manager.save(current_state, status=status, latest_node=latest_node, event=event)
        if saved is not None:
            trace.record_custom_event(saved)

    try:
        save_checkpoint(status="started")
        with MCPToolManager.from_runtime(runtime) as mcp_manager:
            if mcp_manager.tools:
                inputs["mcp_tools"] = mcp_manager.tools
                current_state["mcp_tools"] = mcp_manager.tools
            workflow = build_workflow()
            for mode, event in workflow.stream(
                inputs, stream_mode=["updates", "custom"],
                config={"recursion_limit": 6 * inputs["max_attempts"] + 2},
            ):
                if mode == "custom":
                    latest_node = event.get("node", event.get("from", latest_node))
                    message = event.get("message", event.get("data", {}).get("message"))
                    if isinstance(message, BaseMessage):
                        _merge_graph_update(current_state, {"messages": [message]})
                    trace.record_custom_event(event)
                    if manager.mode == "strict" or _custom_event_needs_checkpoint(event):
                        save_checkpoint(status="running", event=event)
                    yield {"type": "custom_event", "event": event}
                elif mode == "updates":
                    for node, update in event.items():
                        if node == "__interrupt__":
                            raise RuntimeError(
                                "Workflow interrupted before producing a final answer"
                            )
                        latest_node = node
                        _merge_graph_update(current_state, update)
                    trace.record_graph_update(event)
                    save_checkpoint(status="running", event=event)
                    yield {"type": "graph_event", "event": event}
        status = "finished"
    except KeyboardInterrupt:
        current_state["last_error"] = "KeyboardInterrupt"
        trace.record_custom_event({"type": "interrupted", "node": latest_node})
        raise
    except Exception as exc:
        status = "failed"
        current_state["last_error"] = f"{type(exc).__name__}: {exc}"
        trace.record_custom_event({"type": "error", "node": latest_node,
                                   "data": {"error": current_state["last_error"]}})
        raise
    finally:
        pending_error = sys.exception()
        try:
            try:
                save_checkpoint(status=status)
            finally:
                trace.end(status=status, latest_node=latest_node, final_state=current_state)
        except Exception as cleanup_error:
            if pending_error is None:
                raise
            pending_error.add_note(f"Could not finalize persistence: {cleanup_error}")


def stream_session_events(
    task,
    *,
    session_workspace=None,
    max_attempts=3,
    approval_mode="inline",
    approval_handler=None,
    checkpoint_mode="light",
    resume_workspace=None,
    trace_mode="on",
    max_loops=10,
    context_token_limit=DEFAULT_CONTEXT_TOKEN_LIMIT,
    sandbox_mode="local",
    sandbox_image="python:3.11-slim",
    mcp_config=None,
):
    """Stream one multi-turn session turn: user turn -> intent router -> chat or workflow.

    1. Loads or creates the persistent session under
       ``<session_workspace>/.mokioclaw/session`` (defaults to ``./workspace``).
    2. Records the user turn and builds the session context (current workspace
       file list plus recent conversation summaries).
    3. Runs the entry graph (intent_router -> chat_responder or workflow).
       - chat: replies directly and records the assistant turn.
       - workflow: runs build_complex_workflow() and records the assistant turn.
    Yields the same ``custom_event``/``graph_event`` envelopes as
    stream_agent_events plus a ``session_event`` record for each recorded turn.
    """
    if not task.strip():
        raise ValueError("Task must not be empty")
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    workspace = (
        Path(session_workspace).expanduser().resolve()
        if session_workspace is not None
        else Path.cwd() / "workspace"
    )
    runtime = create_runtime(
        workspace,
        approval_mode=approval_mode,
        approval_handler=approval_handler,
        checkpoint_mode=checkpoint_mode,
        resume_from=resume_workspace,
        trace_mode=trace_mode,
        sandbox_mode=sandbox_mode,
        sandbox_image=sandbox_image,
        mcp_config=mcp_config,
    )
    # A resumed run operates in the saved workspace, so the session lives there too.
    workspace = runtime.workspace
    manager = CheckpointManager(runtime, task=task)
    trace = TraceRecorder(runtime, task=task)
    session = load_or_create_session(workspace)
    turn = append_user_turn(session, task)
    session_context = build_session_context(workspace, session)
    save_session(workspace, session)
    inputs = {
        "task": task,
        "runtime": runtime,
        "messages": [],
        "session_id": session["session_id"],
        "session_turn": turn,
        "session_context": session_context,
        "attempts": 0,
        "max_attempts": max_attempts,
        "max_loops": max_loops,
        "context_token_limit": context_token_limit,
    }
    current_state = dict(inputs)
    latest_node = "start"
    status = "interrupted"
    trace.start(inputs, resumed=False, resume_event=None)

    def save_checkpoint(*, status, event=None):
        saved = manager.save(current_state, status=status, latest_node=latest_node, event=event)
        if saved is not None:
            trace.record_custom_event(saved)
        return saved

    def stream_graph(workflow, recursion_limit):
        nonlocal latest_node
        for mode, event in workflow.stream(
            current_state,
            stream_mode=["updates", "custom"],
            config={"recursion_limit": recursion_limit},
        ):
            if mode == "custom":
                latest_node = event.get("node", event.get("from", latest_node))
                message = event.get("message", event.get("data", {}).get("message"))
                if isinstance(message, BaseMessage):
                    _merge_graph_update(current_state, {"messages": [message]})
                trace.record_custom_event(event)
                if manager.mode == "strict" or _custom_event_needs_checkpoint(event):
                    saved = save_checkpoint(status="running", event=event)
                    if saved is not None:
                        yield {"type": "custom_event", "event": saved}
                yield {"type": "custom_event", "event": event}
            elif mode == "updates":
                for node, update in event.items():
                    if node == "__interrupt__":
                        raise RuntimeError("Workflow interrupted before producing a final answer")
                    latest_node = node
                    _merge_graph_update(current_state, update)
                trace.record_graph_update(event)
                saved = save_checkpoint(status="running", event=event)
                if saved is not None:
                    yield {"type": "custom_event", "event": saved}
                yield {"type": "graph_event", "event": event}

    try:
        save_checkpoint(status="started")
        yield {
            "type": "session_event",
            "event": {"type": "user_turn", "turn": turn, "content": task},
        }
        for envelope in stream_graph(build_entry_workflow(), recursion_limit=8):
            yield envelope
        route = current_state.get("intent_route", "workflow")
        if route == "chat":
            answer = current_state.get("final_answer", "")
            append_assistant_turn(
                session, turn=turn, route="chat", content=answer, summary=answer
            )
        else:
            with MCPToolManager.from_runtime(runtime) as mcp_manager:
                if mcp_manager.tools:
                    current_state["mcp_tools"] = mcp_manager.tools
                for envelope in stream_graph(
                    build_complex_workflow(), recursion_limit=6 * max_attempts + 2
                ):
                    yield envelope
            answer = current_state.get("final_answer", "")
            summary = current_state.get("last_actor_summary", "") or answer
            append_assistant_turn(
                session, turn=turn, route="workflow", content=answer, summary=summary
            )
        save_session(workspace, session)
        yield {
            "type": "session_event",
            "event": {"type": "assistant_turn", "turn": turn, "route": route},
        }
        status = "finished"
    except KeyboardInterrupt:
        current_state["last_error"] = "KeyboardInterrupt"
        trace.record_custom_event({"type": "interrupted", "node": latest_node})
        raise
    except Exception as exc:
        status = "failed"
        current_state["last_error"] = f"{type(exc).__name__}: {exc}"
        trace.record_custom_event(
            {"type": "error", "node": latest_node, "data": {"error": current_state["last_error"]}}
        )
        raise
    finally:
        pending_error = sys.exception()
        try:
            try:
                save_checkpoint(status=status)
            finally:
                trace.end(status=status, latest_node=latest_node, final_state=current_state)
        except Exception as cleanup_error:
            if pending_error is None:
                raise
            pending_error.add_note(f"Could not finalize persistence: {cleanup_error}")


def run_agent(
    task: str,
    state: RuntimeState,
    max_attempts: int = 3,
    *,
    max_loops: int = 10,
    context_token_limit: int = DEFAULT_CONTEXT_TOKEN_LIMIT,
    resume: bool = False,
) -> Iterator[AgentEvent]:
    """Stream uniform events; attempt limits count verifier runs, not model turns."""
    if not resume and not task.strip():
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
    checkpoints = CheckpointManager(state, task)
    resume_event = None
    if resume:
        inputs, resume_event = checkpoints.load_resume_inputs(state, task or None, max_attempts)
        task = inputs["task"]
        max_attempts = inputs["max_attempts"]
        inputs.setdefault("max_loops", max_loops)
        inputs.setdefault("context_token_limit", context_token_limit)
        yield resume_event
    saved_state = dict(inputs)
    recorder = TraceRecorder(state, task)
    recorder.start(inputs, resumed=resume, resume_event=resume_event)
    start_event = {
        "type": "start",
        "node": "workflow",
        "attempt": inputs["attempts"] + 1,
        "step": None,
        "data": {
            "task": task,
            "workspace": str(state.workspace),
            "max_attempts": max_attempts,
            "max_loops": inputs["max_loops"],
            "context_token_limit": inputs["context_token_limit"],
        },
    }
    attempts = inputs["attempts"]
    passed = False
    last_node = "planner"
    finished = False
    tools_by_call: dict[tuple[str, str], str] = {}
    tool_count = 0
    trace_status = "interrupted"
    try:
        yield start_event
        if checkpoints.enabled:
            checkpoint_event = checkpoints.save(inputs, latest_node="workflow", event=start_event)
            if checkpoint_event is not None:
                recorder.record_custom_event(checkpoint_event)
                yield checkpoint_event
        with MCPToolManager.from_runtime(state) as mcp_manager:
            if mcp_manager.tools:
                inputs["mcp_tools"] = mcp_manager.tools
                saved_state["mcp_tools"] = mcp_manager.tools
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
                            raise RuntimeError(
                                "Workflow interrupted before producing a final answer"
                            )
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
                        event = {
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
                        _merge_graph_update(saved_state, update)
                        recorder.record_graph_update(event)
                        checkpoint_event = checkpoints.save(
                            saved_state, status="completed" if finished else "running",
                            latest_node=node, event=event,
                        )
                        if checkpoint_event is not None:
                            recorder.record_custom_event(checkpoint_event)
                            yield checkpoint_event
                        yield event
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
                    event = {
                        "type": event_type,
                        "node": node,
                        "attempt": attempts + 1,
                        "step": chunk.get("step"),
                        "data": data,
                    }
                    recorder.record_custom_event(event)
                    if checkpoints.mode == "strict":
                        message = chunk.get("message")
                        if isinstance(message, BaseMessage):
                            saved_state["messages"] = add_messages(
                                saved_state.get("messages", []), [message]
                            )
                        checkpoint_event = checkpoints.save(
                            saved_state, latest_node=node, event=event
                        )
                        if checkpoint_event is not None:
                            recorder.record_custom_event(checkpoint_event)
                            yield checkpoint_event
                    yield event
        if not finished:
            raise RuntimeError("Workflow ended without a final answer")
        trace_status = "completed" if passed else "failed"
    except Exception as exc:
        trace_status = "failed"
        event = {
            "type": "error",
            "node": last_node,
            "attempt": attempts + 1,
            "step": None,
            "data": {"error": f"{type(exc).__name__}: {exc}"},
        }
        saved_state["last_error"] = event["data"]["error"]
        if checkpoints.enabled:
            try:
                checkpoint_event = checkpoints.save(
                    saved_state, status="failed", latest_node=last_node, event=event
                )
                if checkpoint_event is not None:
                    recorder.record_custom_event(checkpoint_event)
                    yield checkpoint_event
            except Exception as checkpoint_error:
                event["data"]["checkpoint_error"] = str(checkpoint_error)
        recorder.record_custom_event(event)
        yield event
        raise
    finally:
        recorder.end(status=trace_status, latest_node=last_node, final_state=saved_state)
