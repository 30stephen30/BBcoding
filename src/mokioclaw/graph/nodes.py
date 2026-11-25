import json
from collections.abc import Callable, Iterator
from copy import deepcopy
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import StructuredTool, ToolException
from langgraph.config import get_stream_writer
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from pydantic import BaseModel, StrictBool

from mokioclaw.agents.code_agent import run_code_agent
from mokioclaw.agents.search_agent import run_search_agent
from mokioclaw.core.session import build_session_context
from mokioclaw.prompts.stage2 import ACTOR_PROMPT
from mokioclaw.prompts.stage3 import PLANNER_PROMPT, VERIFIER_PROMPT
from mokioclaw.prompts.stage4 import CONTEXT_COMPRESSION_PROMPT
from mokioclaw.providers import create_model
from mokioclaw.tools.bash_tool import BashTool
from mokioclaw.tools.file_tools import FileWriteTool
from mokioclaw.tools.registry import build_read_only_tools, build_tools
from mokioclaw.tools.todo_tools import TodoUpdateTool, TodoWriteTool

from .context import DEFAULT_CONTEXT_TOKEN_LIMIT, bounded_transcript, estimate_tokens, fit_messages
from .memory import (
    HISTORY_SUMMARY_PATH,
    _short_text,
    _trim_handoffs,
    build_layered_memory,
    format_input_with_memory,
    format_layered_memory_for_prompt,
    memory_event,
)
from .state import (
    AgentHandoff,
    CompressionEvent,
    LayeredMemory,
    MokioGraphState,
    VerificationCheck,
    VerificationResult,
)

MAX_LOOPS = 10


class _Check(BaseModel):
    name: str
    passed: StrictBool
    detail: str


class _VerificationReport(BaseModel):
    passed: StrictBool
    reason: str
    checks: list[_Check]
    recommended_next_instruction: str


class _LoopLimitError(RuntimeError):
    pass


def _context(state: MokioGraphState) -> dict:
    return {
        "task": state["task"],
        "workspace": str(state["runtime"].workspace),
        "session_context": state.get("session_context", ""),
        "plan_summary": state.get("plan_summary", ""),
        "todos": state.get("todos", []),
        "acceptance_criteria": state.get("acceptance_criteria", []),
        "verification_commands": state.get("verification_commands", []),
        "last_error": state.get("last_error", ""),
        "recommended_next_instruction": state.get("recommended_next_instruction", ""),
        "research_notes": state.get("research_notes", ""),
        "sources": state.get("sources", []),
        "agent_handoffs": state.get("agent_handoffs", []),
        "code_agent_summary": state.get("code_agent_summary", ""),
    }


def _planner_input(state: MokioGraphState, memory: LayeredMemory) -> str:
    return format_input_with_memory(_context(state), memory)


def _verifier_input(context: dict, memory: LayeredMemory) -> str:
    return format_input_with_memory(context, memory)


def _json_content(content: str) -> Any:
    """Parse a model's JSON reply, tolerating code fences, UTF-8 BOM and prose.

    Raises a clear ValueError (not a bare JSONDecodeError) when no JSON payload
    can be found, and recovers real JSON even when the model wrapped it in
    explanatory text. BOM stripping fixes Windows PowerShell 'Out-File -Encoding
    utf8' artifacts (EF BB BF prefix) that made strict parsers fail at byte 1.
    """
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Model returned empty JSON content")
    text = content.strip().lstrip("\ufeff").strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        text = text.strip().lstrip("\ufeff").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Tolerate prose around a single JSON object/array: scan with raw_decode.
        decoder = json.JSONDecoder()
        idx = 0
        n = len(text)
        while idx < n:
            while idx < n and text[idx] in " \t\r\n":
                idx += 1
            if idx >= n:
                break
            if text[idx] in "{[":
                try:
                    obj, _end = decoder.raw_decode(text, idx)
                    return obj
                except json.JSONDecodeError:
                    idx += 1  # skip the malformed chunk and keep scanning
            else:
                idx += 1
        raise ValueError(
            "Model returned unparseable JSON content "
            f"(first 80 chars: {text[:80]!r})"
        ) from None


def _plan_update(payload: Any, state: MokioGraphState) -> dict:
    """Normalize JSON todo strings while keeping existing structured plans valid."""
    if not isinstance(payload, dict) or not isinstance(payload.get("todos"), list):
        raise ValueError("Planner must return a JSON object with a todos list")
    previous = state.get("todos", [])
    used_ids = {
        todo["id"]
        for todo in payload["todos"]
        if isinstance(todo, dict) and isinstance(todo.get("id"), str)
    }
    reserved_ids = used_ids | {todo["id"] for todo in previous}
    todos = []
    for index, todo in enumerate(payload["todos"], start=1):
        if isinstance(todo, str):
            content = todo.strip()
            if not content:
                raise ValueError("Todo content must not be empty")
            existing = next(
                (
                    item
                    for item in previous
                    if item["content"] == content and item["id"] not in used_ids
                ),
                None,
            )
            if existing is not None:
                todo = dict(existing)
            else:
                id_number = index
                while f"todo-{id_number}" in reserved_ids:
                    id_number += 1
                todo = {
                    "id": f"todo-{id_number}",
                    "content": content,
                    "status": "pending",
                    "note": "",
                }
            used_ids.add(todo["id"])
            reserved_ids.add(todo["id"])
        todos.append(todo)
    return TodoWriteTool.model_validate({**payload, "todos": todos}).model_dump()


def _record_handoff(
    state: MokioGraphState,
    writer: Callable[[dict], None] | None,
    target: str,
    instruction: str,
    run: Callable,
) -> dict:
    if writer is not None:
        writer({"type": "handoff", "from": "planner", "to": target, "instruction": instruction})
    handoff: AgentHandoff = {
        "from_agent": "planner",
        "to_agent": target,
        "instruction": instruction,
    }
    state.setdefault("agent_handoffs", []).append(handoff)
    try:
        result = run(state, instruction, writer=writer)
    except Exception as exc:
        handoff["result"] = f"{type(exc).__name__}: {exc}"
        raise
    handoff["result"] = result.get("summary") or result.get("error", "")
    return result


def _call_search_agent_tool(state, writer, instruction):
    """Delegate research and accumulate its useful summary and unique sources."""
    result = _record_handoff(state, writer, "searchAgent", instruction, run_search_agent)
    if result.get("ok"):
        state["research_notes"] = "\n\n".join(
            filter(None, [state.get("research_notes", ""), result.get("summary", "")])
        )
        sources = state.setdefault("sources", [])
        urls = {source.get("url") for source in sources}
        for source in result.get("sources", []):
            if source.get("url") and source["url"] not in urls:
                sources.append(dict(source))
                urls.add(source["url"])
    return result


def _call_code_agent_tool(state, writer, instruction):
    """Delegate implementation, retaining progress and the specialist conversation."""

    def run(state, instruction, *, writer):
        return run_code_agent(
            state, instruction, writer=writer, max_loops=state.get("max_loops", MAX_LOOPS)
        )

    result = _record_handoff(state, writer, "codeAgent", instruction, run)
    if result.get("ok"):
        state["todos"] = deepcopy(result["todos"])
        state["code_agent_summary"] = result["summary"]
        state.setdefault("messages", []).extend(result["messages"])
    return result


def _specialist_observation(result: dict) -> dict:
    # Provider messages and nested event logs stay in state, outside tool JSON.
    return {
        key: result[key]
        for key in ("ok", "summary", "queries", "sources", "todos", "error")
        if key in result
    }


INTENT_ROUTER_PROMPT = """You are the intent router for MokioClaw.
Classify the user's latest input into exactly one route:
- chat: greetings, thanks, identity/help questions, ordinary conceptual Q&A,
  or conversational messages that do not need workspace access.
- workflow: any request that needs creating/editing/reading files, running commands,
  installing packages, searching the web, checking the current project, verifying a
  result, or producing a concrete deliverable.
When session context is provided, use it only to understand whether the latest
input is a continuation of prior coding work. A short follow-up like "继续",
"修一下", or "运行测试" should be workflow if it refers to prior workspace work.
Return only JSON with this shape:
{"route":"chat"|"workflow","reason":"brief reason","confidence":0.0}
If uncertain, choose workflow.
"""

CHAT_RESPONDER_PROMPT = """You are MokioClaw's lightweight chat node.
Answer the user directly and concisely. Do not claim that you read files,
searched the web, ran commands, edited files, or inspected the workspace.
If the user asks for work requiring tools or project context, say that it
should be handled by the workflow route.
If session context is provided, you may use the recent conversation summary to
answer conversational follow-ups, but do not invent workspace facts.
"""


def _session_context(state: MokioGraphState) -> str:
    """Session context for the entry nodes (persistent summary when a runtime is
    available; otherwise a compact in-memory snapshot of the current state)."""
    runtime = state.get("runtime")
    if runtime is not None:
        return build_session_context(runtime.workspace)
    return json.dumps(
        {
            "session_id": state.get("session_id", ""),
            "session_turn": state.get("session_turn", 0),
            "context_summary": _short_text(state.get("context_summary", ""), 1600),
            "recent_messages": bounded_transcript(state.get("messages", []), limit=2000)[-20:],
        },
        ensure_ascii=False,
    )


def intent_router_node(state: MokioGraphState) -> dict:
    """
    1. 用 LLM 判断意图：chat 还是 workflow
    2. 输入：INTENT_ROUTER_PROMPT + 用户输入 + session 上下文
    3. LLM 返回 JSON: {"route": "chat"|"workflow", "reason": "...", "confidence": 0.0-1.0}
    4. 如果 confidence < 0.55 或返回值无效，默认 workflow
    5. 返回 {intent_route, intent_reason, intent_confidence}
    """
    user_input = state.get("task", "") or ""
    messages = [
        SystemMessage(content=INTENT_ROUTER_PROMPT),
        HumanMessage(
            content=json.dumps(
                {"input": user_input, "session_context": _session_context(state)},
                ensure_ascii=False,
            )
        ),
    ]
    try:
        response = create_model().invoke(messages)
        payload = _json_content(response.text)
    except Exception:
        payload = None
    route = "workflow"
    reason = ""
    confidence = 0.0
    if isinstance(payload, dict) and payload.get("route") in {"chat", "workflow"}:
        route = payload["route"]
        reason = str(payload.get("reason", ""))
        try:
            confidence = float(payload.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
    if route == "chat" and confidence < 0.55:
        # Uncertain chat calls fall back to the workflow route.
        route = "workflow"
    try:
        writer = get_stream_writer()
    except RuntimeError:
        writer = None
    if writer is not None:
        writer(
            {
                "node": "intent_router",
                "event": "intent_route",
                "route": route,
                "reason": reason,
                "confidence": confidence,
            }
        )
    return {
        "intent_route": route,
        "intent_reason": reason,
        "intent_confidence": confidence,
    }


def chat_responder_node(state: MokioGraphState) -> dict:
    """
    轻量聊天分支，不调用任何工具：
    1. 用 LLM 直接回复
    2. 输入：CHAT_RESPONDER_PROMPT + 用户输入 + session 上下文
    3. 返回 {chat_response, final_answer}
    """
    user_input = state.get("task", "") or ""
    messages = [
        SystemMessage(content=CHAT_RESPONDER_PROMPT),
        HumanMessage(
            content=json.dumps(
                {"input": user_input, "session_context": _session_context(state)},
                ensure_ascii=False,
            )
        ),
    ]
    response = create_model().invoke(messages)
    chat_response = response.text
    return {
        "chat_response": chat_response,
        "final_answer": chat_response,
        # Record the exchange so later session context can answer conversational follow-ups.
        "messages": [HumanMessage(content=user_input), response],
    }


def intent_route_fn(state: MokioGraphState) -> str:
    return "chat_responder" if state.get("intent_route") == "chat" else "planner"


def planner_node(state: MokioGraphState) -> dict:
    """Publish a plan, delegate specialist work, then summarize it for verification."""
    max_loops = state.get("max_loops", MAX_LOOPS)
    if max_loops < 1:
        raise ValueError("max_loops must be >= 1")
    working = dict(state)
    for key in ("todos", "sources", "agent_handoffs"):
        working[key] = deepcopy(state.get(key, []))
    working["messages"] = list(state.get("messages", []))
    delta_start = len(working["messages"])
    try:
        writer = get_stream_writer()
    except RuntimeError:
        writer = None
    published = False

    def publish_plan(**payload) -> dict:
        """Publish or revise the task plan and its acceptance criteria."""
        nonlocal published
        update = _plan_update(payload, working)
        working.update(update)
        published = True
        return update

    def delegate_search(instruction: str) -> dict:
        """Delegate web or document research to searchAgent."""
        if not published:
            raise ToolException("Call TodoWriteTool before delegating new work")
        result = _call_search_agent_tool(working, writer, instruction)
        if not result.get("ok"):
            raise ToolException(
                result.get("error") or result.get("summary") or "Search agent failed"
            )
        return _specialist_observation(result)

    def delegate_code(instruction: str) -> dict:
        """Delegate workspace file and code implementation to codeAgent."""
        if not published:
            raise ToolException("Call TodoWriteTool before delegating new work")
        result = _call_code_agent_tool(working, writer, instruction)
        if not result.get("ok"):
            raise ToolException(result.get("error") or result.get("summary") or "Code agent failed")
        return _specialist_observation(result)

    tools = [
        StructuredTool.from_function(
            func=publish_plan,
            name="TodoWriteTool",
            args_schema=TodoWriteTool,
            handle_tool_error=True,
        ),
        StructuredTool.from_function(
            func=delegate_search,
            name="CallSearchAgentTool",
            handle_tool_error=True,
        ),
        StructuredTool.from_function(
            func=delegate_code,
            name="CallCodeAgentTool",
            handle_tool_error=True,
        ),
    ]
    model = create_model().bind_tools(tools)
    memory = build_layered_memory(working, node="planner")
    if writer is not None:
        writer(memory_event(memory, node="planner"))
    messages = [
        SystemMessage(content=PLANNER_PROMPT),
        HumanMessage(content=_planner_input(working, memory)),
    ]
    working["messages"].append(messages[1])
    summary = ""
    try:
        for event in _react_events(
            model,
            tools,
            messages,
            max_loops=max_loops,
            token_limit=state.get("context_token_limit", DEFAULT_CONTEXT_TOKEN_LIMIT),
        ):
            if event["event"] in {"model_response", "tool_result"}:
                working["messages"].append(event["message"])
            if writer is not None:
                writer({"node": "planner", **event})
            if event["event"] == "final":
                summary = event["summary"]
    except _LoopLimitError as exc:
        summary = str(exc)
    if not published:
        raise ValueError("Planner must call TodoWriteTool to publish a valid plan")
    return {
        **{
            key: working.get(key, "" if key.endswith("summary") or key == "research_notes" else [])
            for key in (
                "plan_summary",
                "todos",
                "acceptance_criteria",
                "verification_commands",
                "research_notes",
                "sources",
                "agent_handoffs",
                "code_agent_summary",
            )
        },
        "planner_summary": summary,
        "messages": working["messages"][delta_start:],
        "context_next_node": "verifier",
        "memory_snapshot": memory,
    }


def _react_events(
    model: Any,
    tools: list[StructuredTool],
    messages: list[BaseMessage],
    *,
    max_loops: int = MAX_LOOPS,
    token_limit: int = DEFAULT_CONTEXT_TOKEN_LIMIT,
) -> Iterator[dict]:
    """Yield each decision/action/observation while retaining original messages."""
    tools_by_name = {tool.name: tool for tool in tools}
    for step in range(1, max_loops + 1):
        messages[:] = fit_messages(model, messages, token_limit=token_limit)
        yield {
            "event": "model_start",
            "step": step,
            "max_loops": max_loops,
            "message_count": len(messages),
            "messages": list(messages),
        }
        response = model.invoke(messages)
        messages.append(response)
        yield {"event": "model_response", "step": step, "message": response}
        if response.invalid_tool_calls:
            raise ValueError("Model returned invalid tool-call arguments")
        if not response.tool_calls:
            yield {"event": "final", "step": step, "summary": response.text}
            return
        for action_index, call in enumerate(response.tool_calls, start=1):
            yield {
                "event": "tool_start",
                "step": step,
                "tool_call": call,
                "action_index": action_index,
                "action_count": len(response.tool_calls),
            }
            tool = tools_by_name.get(call["name"])
            try:
                if tool is None:
                    raise ValueError(f"Unknown tool: {call['name']}")
                result = tool.invoke(call)
            except Exception as exc:
                result = ToolMessage(
                    content=f"Tool failed: {type(exc).__name__}: {exc}",
                    tool_call_id=call["id"],
                    status="error",
                )
            messages.append(result)
            yield {"event": "tool_result", "step": step, "message": result}
    yield {"event": "loop_limit", "step": max_loops}
    raise _LoopLimitError(f"Agent did not finish within {max_loops} model steps")


def _run_agent(
    model: Any,
    tools: list[StructuredTool],
    messages: list[BaseMessage],
    node: str,
    *,
    max_loops: int = MAX_LOOPS,
    token_limit: int = DEFAULT_CONTEXT_TOKEN_LIMIT,
) -> str:
    try:
        writer = get_stream_writer()
    except RuntimeError:
        # Direct node calls, including tests, have no LangGraph runtime context.
        writer = None
    summary = ""
    for event in _react_events(
        model, tools, messages, max_loops=max_loops, token_limit=token_limit
    ):
        if writer is not None:
            writer({"node": node, **event})
        if event["event"] == "final":
            summary = event["summary"]
    return summary


def actor_node(state: MokioGraphState) -> dict:
    """Execute up to ten model turns; stream events via LangGraph's custom stream.

    Return only newly added messages so the add_messages reducer retains history.
    """
    todos = [dict(todo) for todo in state.get("todos", [])]
    todo_tool = StructuredTool.from_function(
        func=TodoUpdateTool(todos).run,
        name="TodoUpdateTool",
        handle_tool_error=True,
        handle_validation_error="Invalid todo arguments. Check the schema and retry.",
    )
    tools = build_tools(state["runtime"]) + [todo_tool]
    model = create_model().bind_tools(tools)
    history = [
        message for message in state.get("messages", []) if not isinstance(message, SystemMessage)
    ]
    messages = [SystemMessage(content=ACTOR_PROMPT), *history]
    delta_start = len(messages)
    messages.append(HumanMessage(content=json.dumps(_context(state), ensure_ascii=False)))
    try:
        summary = _run_agent(
            model,
            tools,
            messages,
            "actor",
            max_loops=state.get("max_loops", MAX_LOOPS),
            token_limit=state.get("context_token_limit", DEFAULT_CONTEXT_TOKEN_LIMIT),
        )
    except _LoopLimitError as exc:
        summary = str(exc)
        messages.append(AIMessage(content=summary))
    return {
        "messages": messages[delta_start:],
        "last_actor_summary": summary,
        "todos": todos,
    }


def _run_verification_commands(state: MokioGraphState) -> list[VerificationResult]:
    runner = BashTool(state["runtime"])
    results: list[VerificationResult] = []
    for command in state.get("verification_commands", []):
        try:
            output = runner.run(command)
            stderr = output["stderr"]
            if output.get("timed_out"):
                stderr = f"{stderr}\nVerification command timed out".strip()
            results.append(
                {
                    "command": command,
                    "ok": output["exit_code"] == 0 and not output.get("timed_out", False),
                    "exit_code": output["exit_code"],
                    "stdout": output["stdout"],
                    "stderr": stderr,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "command": command,
                    "ok": False,
                    "exit_code": None,
                    "stdout": "",
                    "stderr": f"{type(exc).__name__}: {exc}",
                }
            )
    return results


def verifier_node(state: MokioGraphState) -> dict:
    """Combine independent read-only inspection with actual command exit results."""
    results = _run_verification_commands(state)
    context = {
        **_context(state),
        "last_actor_summary": state.get("last_actor_summary", ""),
        "code_agent_summary": state.get("code_agent_summary", ""),
        "recent_agent_messages": [
            {"type": message.type, "content": message.content}
            for message in state.get("messages", [])[-20:]
            if not isinstance(message, SystemMessage)
        ],
        "verification_results": results,
    }
    memory = None
    try:
        tools = build_read_only_tools(state["runtime"])
        model = create_model().bind_tools(tools)
        memory = build_layered_memory(state, node="verifier")
        try:
            writer = get_stream_writer()
        except RuntimeError:
            writer = None
        if writer is not None:
            writer(memory_event(memory, node="verifier"))
        messages = [
            SystemMessage(content=VERIFIER_PROMPT),
            HumanMessage(content=_verifier_input(context, memory)),
        ]
        summary = _run_agent(
            model,
            tools,
            messages,
            "verifier",
            max_loops=state.get("max_loops", MAX_LOOPS),
            token_limit=state.get("context_token_limit", DEFAULT_CONTEXT_TOKEN_LIMIT),
        )
        report = _VerificationReport.model_validate(_json_content(summary))
        if state.get("acceptance_criteria") and not report.checks:
            raise ValueError("Verifier returned no acceptance checks")
    except Exception as exc:
        report = _VerificationReport(
            passed=False,
            reason=f"Verification failed: {type(exc).__name__}: {exc}",
            checks=[_Check(name="Verifier report", passed=False, detail=str(exc))],
            recommended_next_instruction="Resolve the verification failure and retry.",
        )
    checks: list[VerificationCheck] = [check.model_dump() for check in report.checks]
    checks.extend(
        {
            "name": result["command"],
            "passed": result["ok"],
            "detail": (
                f"exit_code={result['exit_code']}\n"
                f"stdout:\n{result['stdout']}\nstderr:\n{result['stderr']}"
            ),
        }
        for result in results
    )
    passed = report.passed and all(check["passed"] for check in checks)
    errors = [report.reason] + [
        f"{check['name']}: {check['detail']}" for check in checks if not check["passed"]
    ]
    reason = report.reason if passed else "\n".join(errors)
    next_instruction = report.recommended_next_instruction
    if not passed and not next_instruction:
        next_instruction = "Fix the failed verification checks, then run verification again."
    if next_instruction:
        errors.append(f"Next instruction: {next_instruction}")
    last_error = "\n".join(errors) if not passed else ""
    todos = [dict(todo) for todo in state.get("todos", [])]
    for todo in todos:
        if passed:
            todo["status"] = "completed"
        elif todo["status"] in {"completed", "in_progress"}:
            todo["status"] = "pending"
            todo["note"] = "\n".join(filter(None, [todo["note"], last_error]))
    attempts = state.get("attempts", 0) + 1
    return {
        "passed": passed,
        "attempts": attempts,
        "verification_results": results,
        "verification_checks": checks,
        "verification_reason": reason,
        "recommended_next_instruction": next_instruction,
        "last_error": last_error,
        "todos": todos,
        "context_next_node": verifier_route({**state, "passed": passed, "attempts": attempts}),
        **({"memory_snapshot": memory} if memory is not None else {}),
    }


def _estimate_context_tokens(messages: list[BaseMessage], *, model: Any = None) -> int:
    try:
        if model is None:
            model = create_model()
        token_count = estimate_tokens(model, messages)
    except Exception:
        # Include tool calls and structured content even when message content is empty.
        token_count = estimate_tokens(None, messages)
    return token_count


def context_monitor_node(state: MokioGraphState) -> dict:
    """Estimate transcript and layered memory tokens, then flag oversized context."""
    memory_payload = SystemMessage(
        content=format_layered_memory_for_prompt(
            build_layered_memory(state, node="context_monitor")
        )
    )
    token_count = _estimate_context_tokens([*state.get("messages", []), memory_payload])
    return {
        "context_token_count": token_count,
        "context_should_compress": token_count
        > state.get("context_token_limit", DEFAULT_CONTEXT_TOKEN_LIMIT),
        "context_next_node": state.get("context_next_node", "verifier"),
    }


def context_monitor_route(state: MokioGraphState) -> str:
    if state.get("passed"):
        return "final"
    if state.get("context_should_compress"):
        return "context_compressor"
    return state.get("context_next_node", "verifier")


def _compression_summary(payload: Any) -> str:
    """Bound every report section while retaining findings outside its summary field."""
    limits = {
        "summary": 1600,
        "active_goal": 600,
        "completed_work": 1200,
        "open_todos": 1200,
        "important_files": 1000,
        "tool_findings": 1600,
        "sources": 1200,
        "next_steps": 1000,
        "risks": 1000,
    }
    if not isinstance(payload, dict) or any(key not in payload for key in limits):
        raise ValueError("Compressor must return a JSON object with all nine report keys")
    if not isinstance(payload["summary"], str) or not payload["summary"].strip():
        raise ValueError("Compressor must return a non-empty summary string")
    sections = []
    for key, limit in limits.items():
        value = payload[key]
        if not isinstance(value, (str, list, dict)):
            raise ValueError(f"Invalid compression report section: {key}")
        text = value.strip() if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        text = _short_text(text, limit)
        sections.append(text if key == "summary" else f"{key}: {text}")
    return "\n\n".join(sections)


def context_compressor_node(state: MokioGraphState) -> dict:
    """Persist a bounded LLM summary before replacing the transcript through its reducer."""
    memory = build_layered_memory(state, node="context_compressor")
    model = create_model()
    compression_messages = [
        SystemMessage(content=CONTEXT_COMPRESSION_PROMPT),
        HumanMessage(
            content=json.dumps(
                {
                    "messages": bounded_transcript(state.get("messages", [])),
                    "memory": memory,
                    "verification_results": state.get("verification_results", []),
                    "verification_checks": state.get("verification_checks", []),
                    "verification_reason": state.get("verification_reason", ""),
                    "recommended_next_instruction": state.get("recommended_next_instruction", ""),
                },
                ensure_ascii=False,
            )
        ),
    ]
    response = model.invoke(
        fit_messages(
            model,
            compression_messages,
            token_limit=state.get("context_token_limit", DEFAULT_CONTEXT_TOKEN_LIMIT),
        )
    )
    summary = _compression_summary(_json_content(response.text))
    summary_message = AIMessage(content=summary)
    update = {
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), summary_message],
        "context_summary": summary,
        "history_summary": summary,
        "context_should_compress": False,
        "context_next_node": state.get("context_next_node", "verifier"),
        **{
            key: _short_text(state.get(key, ""), limit)
            for key, limit in {
                "plan_summary": 1600,
                "research_notes": 1600,
                "code_agent_summary": 1000,
                "verifier_summary": 1000,
                "planner_summary": 1000,
                "last_actor_summary": 1000,
                "last_error": 1400,
                "verification_reason": 1400,
                "recommended_next_instruction": 1600,
            }.items()
        },
        "sources": memory["working_memory"]["sources"],
        "agent_handoffs": [
            {
                **handoff,
                **{
                    key: _short_text(handoff[key], 1000)
                    for key in ("instruction", "result")
                    if key in handoff
                },
            }
            for handoff in _trim_handoffs(state.get("agent_handoffs", []))
        ],
        "verification_results": [
            {
                **result,
                "stdout": _short_text(result["stdout"], 1200),
                "stderr": _short_text(result["stderr"], 1200),
            }
            for result in state.get("verification_results", [])
        ],
        "verification_checks": [
            {**check, "detail": _short_text(check["detail"], 1000)}
            for check in state.get("verification_checks", [])
        ],
    }
    event: CompressionEvent = {
        "node": "context_compressor",
        "tokens_before": state.get("context_token_count", 0),
        "tokens_after": 0,
        "summary": _short_text(summary, 1600),
    }
    update["compression_events"] = [*deepcopy(state.get("compression_events", [])), event]
    compressed_state = {**state, **update, "messages": [summary_message]}
    snapshot = build_layered_memory(compressed_state, node="context_compressor")
    snapshot["history_summary_store"]["history_exists"] = True
    token_count = _estimate_context_tokens(
        [summary_message, SystemMessage(content=format_layered_memory_for_prompt(snapshot))],
        model=model,
    )
    event["tokens_after"] = token_count
    snapshot["history_summary_store"]["compression_events"][-1]["tokens_after"] = token_count
    update["context_token_count"] = token_count
    update["memory_snapshot"] = snapshot
    FileWriteTool(state["runtime"]).run(HISTORY_SUMMARY_PATH, summary)
    return update


def context_compressor_route(state: MokioGraphState) -> str:
    """Resume the destination selected before compression."""
    return state.get("context_next_node", "verifier")


def final_node(state: MokioGraphState) -> dict:
    """Format the recorded verification outcome without another model call."""
    passed = state.get("passed", False)
    lines = [
        f"Status: {'PASSED' if passed else 'FAILED'}",
        f"Verification attempts: {state.get('attempts', 0)}/{state.get('max_attempts', 3)}",
    ]
    if state.get("task"):
        lines.append(f"Task: {state['task']}")
    if state.get("last_actor_summary"):
        lines.append(f"Actor summary: {state['last_actor_summary']}")
    if state.get("code_agent_summary"):
        lines.append(f"Code agent summary: {state['code_agent_summary']}")
    if state.get("planner_summary"):
        lines.append(f"Supervisor summary: {state['planner_summary']}")
    reason = state.get("verification_reason", "")
    if not passed:
        reason = state.get("last_error") or reason
    if reason:
        lines.append(f"Verification: {reason}")
    next_instruction = state.get("recommended_next_instruction", "")
    if not passed and next_instruction and next_instruction not in reason:
        lines.append(f"Next instruction: {next_instruction}")
    return {"final_answer": "\n".join(lines)}


def verifier_route(state: MokioGraphState) -> str:
    if state.get("passed", False):
        return "final"
    if state.get("attempts", 0) >= state.get("max_attempts", 3):
        return "final"
    return "planner"
