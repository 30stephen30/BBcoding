"""Assemble workspace memory outside the raw messages transcript at runtime."""

import json
from collections.abc import Mapping
from copy import deepcopy
from typing import Any, TypedDict

from langchain_core.tools import ToolException

from mokioclaw.core.paths import require_file, resolve_workspace_path
from mokioclaw.core.state import RuntimeState

from .state import AgentHandoff, LayeredMemory, RulesLayer

NOTEPAD_PATH = "NOTEPAD.md"
INTERNAL_NOTEPAD_PATH = ".mokioclaw/notepad.md"
HISTORY_SUMMARY_PATH = "HISTORY_SUMMARY.md"

RULES_LAYER: RulesLayer = {
    "scope": "workspace",
    "storage": "internal",
    "rules": [
        "Work inside the current workspace only.",
        "Use paths relative to the workspace; do not prefix paths with workspace/.",
        "Keep durable task context outside the raw messages transcript when possible.",
        "Treat TODO.md as working plan state, NOTEPAD.md as durable notes, "
        "and HISTORY_SUMMARY.md as compressed history.",
        "Do not expose memory write tools to agents; layered memory is assembled by the runtime.",
    ],
}


class MemoryDocument(TypedDict):
    exists: bool
    content: str


def _read_memory_document(runtime: RuntimeState, file_path: str) -> MemoryDocument:
    path = resolve_workspace_path(runtime, file_path)
    if not path.exists():
        return {"exists": False, "content": ""}
    path = require_file(runtime, file_path)
    try:
        return {"exists": True, "content": path.read_text(encoding="utf-8")}
    except (OSError, UnicodeError) as exc:
        raise ToolException(f"Cannot read {file_path}: {exc}") from exc


def read_notepad(runtime: RuntimeState) -> MemoryDocument:
    """Read durable notes from NOTEPAD.md and .mokioclaw/notepad.md without mutating files."""
    legacy = _read_memory_document(runtime, NOTEPAD_PATH)
    internal = _read_memory_document(runtime, INTERNAL_NOTEPAD_PATH)
    if legacy["exists"] and internal["exists"]:
        parts = [doc["content"].strip() for doc in (legacy, internal) if doc["content"].strip()]
        return {"exists": True, "content": "\n\n".join(parts)}
    return internal if internal["exists"] else legacy


def read_history_summary(runtime: RuntimeState) -> MemoryDocument:
    """Read compressed history from HISTORY_SUMMARY.md inside the workspace."""
    return _read_memory_document(runtime, HISTORY_SUMMARY_PATH)


def _short_text(text: str, limit: int) -> str:
    """Keep text within the character budget, including the trailing ellipsis."""
    if limit < 0:
        raise ValueError("limit must be >= 0")
    if len(text) <= limit:
        return text
    if limit < 3:
        return "." * limit
    return text[: limit - 3] + "..."


def _trim_handoffs(handoffs: list[AgentHandoff]) -> list[AgentHandoff]:
    """Retain detached copies of the six most recent specialist handoffs."""
    return deepcopy(handoffs[-6:])


def build_layered_memory(state: Mapping[str, Any], *, node: str = "graph") -> LayeredMemory:
    """Build a detached prompt snapshot of rules, task state, and durable history."""
    runtime = state["runtime"]
    notepad = read_notepad(runtime)
    history = read_history_summary(runtime)
    history_summary = state.get("history_summary", "") or history.get("content", "")

    memory: LayeredMemory = {
        "rules": dict(RULES_LAYER),
        "working_memory": {
            "node": node,
            "task": state.get("task", ""),
            "session_id": state.get("session_id", ""),
            "session_turn": state.get("session_turn", 0),
            "plan_summary": state.get("plan_summary", ""),
            "todos": state.get("todos", []),
            "acceptance_criteria": state.get("acceptance_criteria", []),
            "verification_commands": state.get("verification_commands", []),
            "research_notes": _short_text(state.get("research_notes", ""), 1600),
            "sources": [
                {"title": source.get("title", ""), "url": source.get("url", "")}
                for source in state.get("sources", [])
            ],
            "agent_handoffs": _trim_handoffs(state.get("agent_handoffs", [])),
            "code_agent_summary": _short_text(state.get("code_agent_summary", ""), 1000),
            "verifier_summary": _short_text(state.get("verifier_summary", ""), 1000),
            "last_error": _short_text(state.get("last_error", ""), 1400),
            "attempts": state.get("attempts", 0),
            "max_attempts": state.get("max_attempts", 3),
        },
        "history_summary_store": {
            "history_path": HISTORY_SUMMARY_PATH,
            "history_exists": history.get("exists", False),
            "history_summary": _short_text(history_summary, 2200),
            "notepad_path": NOTEPAD_PATH,
            "notepad_exists": notepad.get("exists", False),
            "notepad": _short_text(notepad.get("content", ""), 1800),
            "context_summary": _short_text(state.get("context_summary", ""), 1600),
            "compression_events": state.get("compression_events", [])[-3:],
        },
    }
    return deepcopy(memory)


def format_layered_memory_for_prompt(memory: LayeredMemory) -> str:
    """Render layered memory as readable JSON, preserving Unicode text."""
    return json.dumps(memory, ensure_ascii=False, indent=2)


def format_input_with_memory(payload: Mapping[str, Any], memory: LayeredMemory) -> str:
    """Append the formatted memory to task input while preserving one JSON object."""
    if "memory" in payload:
        raise ValueError("Task input must not already contain a memory field")
    task_input = json.dumps(dict(payload), ensure_ascii=False)
    separator = "," if payload else ""
    return (
        task_input[:-1]
        + separator
        + '\n"memory": '
        + format_layered_memory_for_prompt(memory)
        + "\n}"
    )


def memory_event(memory: LayeredMemory, *, node: str) -> dict:
    """Expose a detached snapshot through the runtime's existing event stream."""
    return {"type": "memory", "node": node, "memory": deepcopy(memory)}
