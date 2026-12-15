from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from mokioclaw.core.state import RuntimeState


class TodoItem(TypedDict):
    id: str
    content: str
    status: str  # "pending" | "in_progress" | "completed" | "blocked"
    note: str


class SourceItem(TypedDict, total=False):
    title: str
    url: str
    content: str
    score: float | None


class AgentHandoff(TypedDict, total=False):
    from_agent: str
    to_agent: str
    instruction: str
    result: str


class CompressionEvent(TypedDict, total=False):
    node: str
    tokens_before: int
    tokens_after: int
    summary: str


class RulesLayer(TypedDict):
    scope: str
    storage: str
    rules: list[str]


class WorkingMemory(TypedDict):
    node: str
    task: str
    session_id: str
    session_turn: int
    plan_summary: str
    todos: list[TodoItem]
    acceptance_criteria: list[str]
    verification_commands: list[str]
    research_notes: str
    sources: list[SourceItem]
    agent_handoffs: list[AgentHandoff]
    code_agent_summary: str
    verifier_summary: str
    last_error: str
    attempts: int
    max_attempts: int


class HistorySummaryStore(TypedDict):
    history_path: str
    history_exists: bool
    history_summary: str
    notepad_path: str
    notepad_exists: bool
    notepad: str
    context_summary: str
    compression_events: list[CompressionEvent]


class LayeredMemory(TypedDict):
    rules: RulesLayer
    working_memory: WorkingMemory
    history_summary_store: HistorySummaryStore


class VerificationResult(TypedDict):
    command: str
    ok: bool
    exit_code: int | None
    stdout: str
    stderr: str


class VerificationCheck(TypedDict):
    name: str
    passed: bool
    detail: str


class MokioGraphState(TypedDict, total=False):
    task: str
    runtime: RuntimeState
    mcp_tools: list[Any]
    session_id: str
    session_turn: int
    session_context: str
    messages: Annotated[list[BaseMessage], add_messages]
    intent_route: str
    intent_reason: str
    intent_confidence: float
    chat_response: str
    context_summary: str
    context_token_count: int
    context_token_limit: int
    context_should_compress: bool
    context_next_node: str
    compression_events: list[CompressionEvent]
    memory_snapshot: LayeredMemory
    history_summary: str
    plan_summary: str
    todos: list[TodoItem]
    acceptance_criteria: list[str]
    verification_commands: list[str]
    verification_results: list[VerificationResult]
    verification_checks: list[VerificationCheck]
    verification_reason: str
    recommended_next_instruction: str
    last_actor_summary: str
    planner_summary: str
    research_notes: str
    sources: list[SourceItem]
    agent_handoffs: list[AgentHandoff]
    code_agent_summary: str
    verifier_summary: str
    last_error: str
    passed: bool
    attempts: int
    max_attempts: int
    max_loops: int
    final_answer: str
