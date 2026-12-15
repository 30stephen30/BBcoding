"""CLI runner for the 15-case + Harness benchmark lightweight Agent Eval suite."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import platform
import re
import sys
import tempfile
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import ToolException

from mokioclaw.agents import code_agent, search_agent
from mokioclaw.core.agent import run_agent
from mokioclaw.core.checkpoint import CheckpointManager
from mokioclaw.core.paths import resolve_workspace_path
from mokioclaw.core.sandbox import DockerCommandExecutor, validate_docker_image
from mokioclaw.core.state import RuntimeState
from mokioclaw.graph import nodes
from mokioclaw.graph.context import estimate_tokens
from mokioclaw.graph.workflow import build_entry_workflow
from mokioclaw.providers import create_model as real_create_model
from mokioclaw.providers.config import load_environment
from mokioclaw.tools.bash_tool import BashTool

from .cases import (
    CODING_CASES,
    CONTEXT_CASES,
    INTENT_CASES,
    CodingEvalCase,
    ContextEvalCase,
)

_KEY_PATTERN = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{8,}|tvly-[A-Za-z0-9_-]{8,})\b")
_SECRET_ENV_NAMES = (
    "OPENAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "ZHIPU_API_KEY",
    "TAVILY_API_KEY",
)


def _known_secrets() -> list[str]:
    secrets: list[str] = []
    for key, value in os.environ.items():
        upper = key.upper()
        if (
            upper in _SECRET_ENV_NAMES
            or upper.endswith("_API_KEY")
            or upper.endswith("_SECRET")
            or upper.endswith("_TOKEN")
        ):
            stripped = value.strip()
            if len(stripped) >= 6:
                secrets.append(stripped)
    return secrets


def redact_secrets(value: Any) -> Any:
    """Recursively strip any API key or token-like string from reports."""
    if isinstance(value, dict):
        sanitized = {}
        for key, item in value.items():
            if any(tok in str(key).lower() for tok in ("api_key", "secret", "password", "token")):
                if str(key).lower() not in {
                    "total_tokens",
                    "raw_cumulative_tokens",
                    "compressed_peak_tokens",
                    "peak_token_reduction_pct",
                    "context_token_limit",
                    "target_token",
                }:
                    sanitized[key] = "[REDACTED]"
                    continue
            sanitized[key] = redact_secrets(item)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [redact_secrets(item) for item in value]
    if isinstance(value, str):
        text = value
        for secret in _known_secrets():
            text = text.replace(secret, "[REDACTED]")
        text = _KEY_PATTERN.sub("[REDACTED]", text)
        return text
    return value


def _sanitize_url(raw_url: str | None) -> str | None:
    if not raw_url:
        return None
    parts = urlsplit(raw_url.strip())
    netloc = parts.hostname or ""
    if parts.port:
        netloc = f"{netloc}:{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _write_setup_files(workspace: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = workspace / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


@contextlib.contextmanager
def _ensure_venv_on_path() -> Iterator[None]:
    """Ensure the active interpreter's Scripts/bin directory precedes PATH for BashTool."""
    scripts_dir = str(Path(sys.executable).parent)
    previous = os.environ.get("PATH", "")
    parts = previous.split(os.pathsep) if previous else []
    if scripts_dir not in parts:
        os.environ["PATH"] = scripts_dir + os.pathsep + previous
    try:
        yield
    finally:
        os.environ["PATH"] = previous


@contextlib.contextmanager
def _patch_create_model(factory) -> Iterator[None]:
    orig_nodes = nodes.create_model
    orig_code = code_agent.create_model
    orig_search = search_agent.create_model
    nodes.create_model = factory
    code_agent.create_model = factory
    search_agent.create_model = factory
    try:
        yield
    finally:
        nodes.create_model = orig_nodes
        code_agent.create_model = orig_code
        search_agent.create_model = orig_search


# ---------------------------------------------------------------------------
# Tool-call pairing validator & Model observer (Dimension C)
# ---------------------------------------------------------------------------


def count_pairing_errors(messages: list[BaseMessage]) -> int:
    """Verify every AIMessage tool_call is immediately paired with its ToolMessage."""
    errors = 0
    idx = 0
    total = len(messages)
    while idx < total:
        msg = messages[idx]
        if isinstance(msg, AIMessage) and msg.tool_calls:
            expected_ids = [str(call.get("id", "")) for call in msg.tool_calls]
            idx += 1
            actual_ids: list[str] = []
            while idx < total and isinstance(messages[idx], ToolMessage) and len(actual_ids) < len(
                expected_ids
            ):
                actual_ids.append(str(messages[idx].tool_call_id))
                idx += 1
            if len(actual_ids) != len(expected_ids) or set(actual_ids) != set(expected_ids):
                errors += 1
            continue
        if isinstance(msg, ToolMessage):
            errors += 1
        idx += 1
    return errors


class _ContextObserver:
    def __init__(self) -> None:
        self.pairing_errors = 0
        self.request_count = 0
        self.compressed_peak_tokens = 0
        self.request_tokens: list[int] = []

    def record_request(self, model: Any, messages: list[BaseMessage]) -> None:
        self.request_count += 1
        self.pairing_errors += count_pairing_errors(messages)
        tokens = estimate_tokens(model, messages)
        self.request_tokens.append(tokens)
        if tokens > self.compressed_peak_tokens:
            self.compressed_peak_tokens = tokens


class ObservingModelWrapper:
    """Wrap any LangChain/mock chat model to audit outgoing messages and peak tokens."""

    def __init__(self, inner: Any, observer: _ContextObserver) -> None:
        self._inner = inner
        self._observer = observer

    def bind_tools(self, tools: Any) -> ObservingModelWrapper:
        bound = self._inner.bind_tools(tools) if hasattr(self._inner, "bind_tools") else self._inner
        return ObservingModelWrapper(bound, self._observer)

    def get_num_tokens_from_messages(self, messages: list[BaseMessage]) -> int:
        if hasattr(self._inner, "get_num_tokens_from_messages"):
            return self._inner.get_num_tokens_from_messages(messages)
        return estimate_tokens(None, messages)

    def invoke(self, messages: list[BaseMessage]) -> Any:
        self._observer.record_request(self._inner, list(messages))
        return self._inner.invoke(messages)


# ---------------------------------------------------------------------------
# Deterministic Mock Models for --mode mock
# ---------------------------------------------------------------------------


def _usage(prompt_tokens: int, completion_tokens: int) -> dict[str, int]:
    return {
        "input_tokens": prompt_tokens,
        "output_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


class _MockCodingModel:
    """Deterministic model driving real planner -> codeAgent -> verifier loops."""

    def __init__(self, case: CodingEvalCase, workspace: Path, tracker: dict[str, int]) -> None:
        self._case = case
        self._workspace = workspace
        self._tracker = tracker
        self._tools: set[str] = set()
        self._step = 0

    def bind_tools(self, tools: list[Any]) -> _MockCodingModel:
        self._tools = {tool.name for tool in tools}
        return self

    def get_num_tokens_from_messages(self, messages: list[BaseMessage]) -> int:
        return sum(max(1, len(str(m.content)) // 4) + 16 for m in messages)

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        self._step += 1
        system_text = str(messages[0].content) if messages else ""
        # 1. Planner
        if "TodoWriteTool" in self._tools and "CallCodeAgentTool" in self._tools:
            if self._step == 1:
                self._tracker["attempt"] += 1
                attempt = self._tracker["attempt"]
                plan = {
                    "plan_summary": f"Attempt {attempt}: {self._case.title}",
                    "todos": [
                        {
                            "id": "todo-1",
                            "content": f"Implement {self._case.id}",
                            "status": "pending",
                            "note": "",
                        }
                    ],
                    "acceptance_criteria": [f"Verification passes for {self._case.id}"],
                    "verification_commands": [],
                }
                return AIMessage(
                    content="Publishing plan and delegating to codeAgent.",
                    tool_calls=[
                        {"name": "TodoWriteTool", "args": plan, "id": f"plan-{attempt}"},
                        {
                            "name": "CallCodeAgentTool",
                            "args": {"instruction": f"Complete {self._case.id} attempt {attempt}"},
                            "id": f"code-{attempt}",
                        },
                    ],
                    usage_metadata=_usage(220, 90),
                )
            return AIMessage(
                content="Delegation completed; ready for verification.",
                usage_metadata=_usage(260, 40),
            )

        # 2. Code Agent
        if "FileWriteTool" in self._tools:
            attempt = max(1, self._tracker["attempt"])
            if self._step == 1:
                calls: list[dict[str, Any]] = [
                    {
                        "name": "TodoUpdateTool",
                        "args": {"id": "todo-1", "status": "in_progress"},
                        "id": f"tu-start-{attempt}",
                    }
                ]
                if self._case.mock_grep_pattern:
                    calls.append(
                        {
                            "name": "GrepTool",
                            "args": {"pattern": self._case.mock_grep_pattern},
                            "id": f"grep-{attempt}",
                        }
                    )
                for idx, rel in enumerate(self._case.mock_reads):
                    calls.append(
                        {
                            "name": "FileReadTool",
                            "args": {"file_path": rel},
                            "id": f"read-{attempt}-{idx}",
                        }
                    )
                return AIMessage(
                    content="Inspecting workspace files before editing.",
                    tool_calls=calls,
                    usage_metadata=_usage(300, 70),
                )
            if self._step == 2:
                files = (
                    self._case.mock_first_attempt_files
                    if attempt == 1
                    else self._case.mock_final_files
                )
                calls = [
                    {
                        "name": "FileWriteTool",
                        "args": {"file_path": rel, "content": content},
                        "id": f"write-{attempt}-{idx}",
                    }
                    for idx, (rel, content) in enumerate(files.items())
                ]
                calls.append(
                    {
                        "name": "TodoUpdateTool",
                        "args": {"id": "todo-1", "status": "completed"},
                        "id": f"tu-done-{attempt}",
                    }
                )
                return AIMessage(
                    content="Applying implementation changes.",
                    tool_calls=calls,
                    usage_metadata=_usage(360, 140),
                )
            return AIMessage(
                content=f"Completed code changes for {self._case.id} (attempt {attempt}).",
                usage_metadata=_usage(320, 45),
            )

        # 3. Verifier (deterministic pass/fail matching attempt-1 vs retry fix)
        if "verifier" in system_text.lower() or "verification" in system_text.lower():
            attempt = max(1, self._tracker["attempt"])
            passed = (
                self._case.mock_first_attempt_files == self._case.mock_final_files
                or attempt >= 2
            )
            detail = (
                "All checks passed"
                if passed
                else f"Remaining defects detected on attempt {attempt} for {self._case.id}"
            )
            report = {
                "passed": passed,
                "reason": "All checks passed." if passed else f"Verification failed: {detail}",
                "checks": [{"name": self._case.id, "passed": passed, "detail": detail}],
                "recommended_next_instruction": (
                    "" if passed else f"Fix remaining failure in {self._case.id}: {detail}"
                ),
            }
            return AIMessage(content=json.dumps(report), usage_metadata=_usage(240, 80))

        # 4. Fallback / context compressor
        return AIMessage(
            content=json.dumps(
                {
                    "summary": f"Progress summary for {self._case.id}",
                    "active_goal": self._case.title,
                    "completed_work": "Applied initial edits",
                    "open_todos": "Finish verification",
                    "important_files": list(self._case.mock_final_files.keys()),
                    "tool_findings": "Inspected workspace",
                    "sources": [],
                    "next_steps": "Verify workspace",
                    "risks": "None",
                }
            ),
            usage_metadata=_usage(200, 80),
        )


class _MockIntentModel:
    """Deterministic intent router + chat responder mock."""

    _WORKFLOW_HINTS = ("新建", "创建", "修复", "排查", "测试", "pytest", ".py", "修改", "重构")

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        system = str(messages[0].content) if messages else ""
        payload = json.loads(str(messages[1].content))
        text = str(payload.get("input", ""))
        if "intent router" in system.lower():
            is_workflow = any(hint in text.lower() for hint in self._WORKFLOW_HINTS)
            route = "workflow" if is_workflow else "chat"
            return AIMessage(
                content=json.dumps(
                    {
                        "route": route,
                        "reason": f"Mock classification as {route}",
                        "confidence": 0.95,
                    },
                    ensure_ascii=False,
                ),
                usage_metadata=_usage(120, 35),
            )
        return AIMessage(
            content="这是一个轻量对话回答，不访问工作区工具。",
            usage_metadata=_usage(110, 30),
        )


class _MockContextModel:
    """Deterministic model that performs large FileReadTool reads to trigger compression."""

    def __init__(self, case: ContextEvalCase, workspace: Path) -> None:
        self._case = case
        self._workspace = workspace
        self._tools: set[str] = set()
        self._step = 0

    def bind_tools(self, tools: list[Any]) -> _MockContextModel:
        self._tools = {tool.name for tool in tools}
        return self

    def get_num_tokens_from_messages(self, messages: list[BaseMessage]) -> int:
        # ~1 token per 3.5 UTF-8 bytes so large files reliably trigger 6000/8000 budgets.
        return sum(max(1, len(m.model_dump_json().encode("utf-8")) // 3) + 32 for m in messages)

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        self._step += 1
        system_text = str(messages[0].content) if messages else ""

        if "TodoWriteTool" in self._tools and "CallCodeAgentTool" in self._tools:
            if self._step == 1:
                plan = {
                    "plan_summary": f"Read large files for {self._case.id} and write output",
                    "todos": [
                        {
                            "id": "todo-1",
                            "content": "Read input files and record findings",
                            "status": "pending",
                            "note": "",
                        },
                        {
                            "id": "todo-2",
                            "content": "Write final verified output file",
                            "status": "pending",
                            "note": "",
                        },
                    ],
                    "acceptance_criteria": ["Output file matches expected values"],
                    "verification_commands": [],
                }
                calls: list[dict[str, Any]] = [
                    {"name": "TodoWriteTool", "args": plan, "id": "ctx-plan"},
                    {
                        "name": "CallCodeAgentTool",
                        "args": {"instruction": f"Phase 1: {self._case.task_prompt}"},
                        "id": "ctx-delegate-1",
                    },
                    {
                        "name": "CallCodeAgentTool",
                        "args": {
                            "instruction": (
                                f"Phase 2: Re-check {self._case.read_files[-1]} "
                                "and confirm final output."
                            )
                        },
                        "id": "ctx-delegate-2",
                    },
                ]
                return AIMessage(
                    content="Delegating large-file analysis to codeAgent.",
                    tool_calls=calls,
                    usage_metadata=_usage(250, 90),
                )
            return AIMessage(content="Code agent finished reading and writing output.")

        if "FileWriteTool" in self._tools:
            # Read each large file one per step so fit_messages() exercises multi-turn trimming.
            if self._step <= len(self._case.read_files):
                target = self._case.read_files[self._step - 1]
                return AIMessage(
                    content=f"Reading {target}",
                    tool_calls=[
                        {
                            "name": "FileReadTool",
                            "args": {"file_path": target},
                            "id": f"ctx-read-{self._step}",
                        }
                    ],
                    usage_metadata=_usage(400, 40),
                )
            if self._step == len(self._case.read_files) + 1:
                markers = " ".join(
                    f"[{name}: verified marker extracted]" for name in self._case.read_files
                )
                note_text = (
                    f"Completed reading {', '.join(self._case.read_files)}. "
                    + markers
                    + " "
                    + ("detailed_audit_trail " * 60)
                )
                calls = [
                    {
                        "name": "NotepadAppendTool",
                        "args": {"content": note_text},
                        "id": "ctx-notepad",
                    },
                    *[
                        {
                            "name": "FileWriteTool",
                            "args": {"file_path": rel, "content": content},
                            "id": f"ctx-write-{idx}",
                        }
                        for idx, (rel, content) in enumerate(self._case.mock_output_files.items())
                    ],
                ]
                return AIMessage(
                    content="Recording findings to notepad and writing extracted output file.",
                    tool_calls=calls,
                    usage_metadata=_usage(450, 60),
                )
            return AIMessage(content="Finished extracting values from all files.")

        if "compression" in system_text.lower() or "active_goal" in system_text.lower():
            read_list = ", ".join(self._case.read_files)
            return AIMessage(
                content=json.dumps(
                    {
                        "summary": f"Compressed large tool logs for {self._case.id}.",
                        "active_goal": self._case.title,
                        "completed_work": f"Read {read_list} and wrote output.",
                        "open_todos": "Run verification",
                        "important_files": list(self._case.mock_output_files.keys()),
                        "tool_findings": "Extracted required markers from large log files.",
                        "sources": [],
                        "next_steps": "Verify written output file",
                        "risks": "None",
                    }
                ),
                usage_metadata=_usage(500, 120),
            )

        passed, detail = self._case.verify_fn(self._workspace)
        return AIMessage(
            content=json.dumps(
                {
                    "passed": passed,
                    "reason": "Verified output." if passed else detail,
                    "checks": [{"name": self._case.id, "passed": passed, "detail": detail}],
                    "recommended_next_instruction": "" if passed else detail,
                }
            ),
            usage_metadata=_usage(240, 70),
        )


# ---------------------------------------------------------------------------
# Dimension A runner
# ---------------------------------------------------------------------------


def _extract_token_metrics(events: list[dict[str, Any]]) -> dict[str, Any]:
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    cache_read = 0
    seen = False
    for event in events:
        if event.get("type") != "model_response":
            continue
        usage = (event.get("data", {}).get("message") or {}).get("token_usage")
        if isinstance(usage, dict) and usage:
            seen = True
            in_tok = int(usage.get("input_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)
            tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
            details = usage.get("input_token_details") or {}
            cache_tok = int(details.get("cache_read") or 0) if isinstance(details, dict) else 0
            input_tokens += in_tok
            output_tokens += out_tok
            total_tokens += tot_tok
            cache_read += cache_tok
    if not seen:
        return {
            "total_tokens": None,
            "input_tokens": None,
            "output_tokens": None,
            "cache_read_tokens": None,
            "cache_hit_rate": None,
        }
    return {
        "total_tokens": total_tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": cache_read,
        "cache_hit_rate": round(cache_read / input_tokens, 4) if input_tokens > 0 else 0.0,
    }


def _run_single_coding_attempt(
    case: CodingEvalCase, *, max_attempts: int, mode: str
) -> dict[str, Any]:
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"mokio-eval-{case.id}-a{max_attempts}-") as tmp:
        workspace = Path(tmp) / "ws"
        workspace.mkdir(parents=True, exist_ok=True)
        _write_setup_files(workspace, case.setup_files)
        state = RuntimeState(
            workspace=workspace,
            approval_mode="auto",
            checkpoint_mode="off",
            trace_mode="off",
        )
        events: list[dict[str, Any]] = []
        error: str | None = None
        tracker = {"attempt": 0}
        patch_ctx = (
            _patch_create_model(lambda: _MockCodingModel(case, workspace, tracker))
            if mode == "mock"
            else contextlib.nullcontext()
        )
        try:
            with patch_ctx:
                for event in run_agent(case.task_prompt, state, max_attempts=max_attempts):
                    events.append(event)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        verified, detail = case.verify_fn(workspace)
        duration_s = round(time.perf_counter() - start, 3)

    attempts = 0
    tool_calls = 0
    for event in events:
        if event.get("type") == "tool_start":
            tool_calls += 1
        elif event.get("type") == "node_update" and event.get("node") in {"verifier", "final"}:
            attempts = max(attempts, int(event.get("data", {}).get("attempts") or 0))
    if attempts == 0:
        attempts = 1
    token_metrics = _extract_token_metrics(events)
    if mode == "live":
        print(
            f"[live:A] {case.id} (max_attempts={max_attempts}): "
            f"{'PASS' if verified else 'FAIL'} attempts={attempts} "
            f"tools={tool_calls} duration={duration_s}s"
            + (f" err={error}" if error else ""),
            flush=True,
        )
    return {
        "max_attempts": max_attempts,
        "passed": verified,
        "verify_detail": detail,
        "attempts": attempts,
        "tool_calls": tool_calls,
        "duration_s": duration_s,
        **token_metrics,
        "error": error,
    }


def run_dimension_a(mode: str, *, concurrency: int = 1) -> dict[str, Any]:
    case_results: list[dict[str, Any]] = []
    pass1_count = 0
    pass3_count = 0
    improved_count = 0
    attempts_list: list[int] = []
    tool_calls_list: list[int] = []
    durations_list: list[float] = []
    token_values: list[int] = []
    input_values: list[int] = []
    cache_values: list[int] = []

    workers = max(1, concurrency) if mode == "live" else 1
    jobs = [(case, ma) for case in CODING_CASES for ma in (1, 3)]
    outcomes: dict[tuple[str, int], dict[str, Any]] = {}

    with _ensure_venv_on_path():
        if workers == 1:
            for case, ma in jobs:
                outcomes[(case.id, ma)] = _run_single_coding_attempt(
                    case, max_attempts=ma, mode=mode
                )
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {
                    pool.submit(_run_single_coding_attempt, case, max_attempts=ma, mode=mode): (
                        case.id,
                        ma,
                    )
                    for case, ma in jobs
                }
                for future, key in future_map.items():
                    outcomes[key] = future.result()

    for case in CODING_CASES:
        run_1 = outcomes[(case.id, 1)]
        run_3 = outcomes[(case.id, 3)]
        if run_1["passed"]:
            pass1_count += 1
        if run_3["passed"]:
            pass3_count += 1
        if (not run_1["passed"]) and run_3["passed"]:
            improved_count += 1
        attempts_list.append(run_3["attempts"])
        tool_calls_list.append(run_3["tool_calls"])
        durations_list.append(run_3["duration_s"])
        for run_item in (run_1, run_3):
            if run_item["total_tokens"] is not None:
                token_values.append(run_item["total_tokens"])
            if run_item.get("input_tokens") is not None:
                input_values.append(run_item["input_tokens"])
            if run_item.get("cache_read_tokens") is not None:
                cache_values.append(run_item["cache_read_tokens"])
        case_results.append(
            {
                "id": case.id,
                "title": case.title,
                "pass_at_1": run_1,
                "pass_at_3": run_3,
                "improved": (not run_1["passed"]) and run_3["passed"],
            }
        )

    total = len(CODING_CASES)
    total_input = sum(input_values) if input_values else 0
    total_cache = sum(cache_values) if cache_values else 0
    return {
        "total_cases": total,
        "pass_at_1_count": pass1_count,
        "pass_at_3_count": pass3_count,
        "pass_at_1_rate": round(pass1_count / total, 4) if total else 0.0,
        "pass_at_3_rate": round(pass3_count / total, 4) if total else 0.0,
        "improved_count": improved_count,
        "avg_attempts": round(sum(attempts_list) / total, 2) if total else 0.0,
        "avg_tool_calls": round(sum(tool_calls_list) / total, 2) if total else 0.0,
        "avg_duration_s": round(sum(durations_list) / total, 3) if total else 0.0,
        "total_tokens": sum(token_values) if token_values else None,
        "cache_read_tokens": total_cache if input_values else None,
        "cache_hit_rate": round(total_cache / total_input, 4) if total_input > 0 else None,
        "cases": case_results,
    }


# ---------------------------------------------------------------------------
# Dimension B runner
# ---------------------------------------------------------------------------


def _run_single_intent_case(case: Any, *, mode: str) -> dict[str, Any]:
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"mokio-eval-{case.id}-") as tmp:
        workspace = Path(tmp) / "ws"
        workspace.mkdir(parents=True, exist_ok=True)
        runtime = RuntimeState(
            workspace=workspace,
            approval_mode="auto",
            checkpoint_mode="off",
            trace_mode="off",
        )
        inputs = {
            "task": case.prompt,
            "runtime": runtime,
            "messages": [],
            "session_id": f"eval-{case.id}",
            "session_turn": 1,
        }
        error: str | None = None
        actual_route = None
        confidence = None
        reason = ""
        patch_ctx = (
            _patch_create_model(lambda: _MockIntentModel())
            if mode == "mock"
            else contextlib.nullcontext()
        )
        try:
            with patch_ctx:
                output = build_entry_workflow().invoke(inputs)
            actual_route = output.get("intent_route")
            confidence = output.get("intent_confidence")
            reason = str(output.get("intent_reason", ""))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        correct = actual_route == case.expected_route
        if mode == "live":
            print(
                f"[live:B] {case.id}: expected={case.expected_route} "
                f"actual={actual_route} conf={confidence}",
                flush=True,
            )
        return {
            "id": case.id,
            "prompt": case.prompt,
            "expected_route": case.expected_route,
            "actual_route": actual_route,
            "confidence": confidence,
            "reason": reason,
            "correct": correct,
            "duration_s": round(time.perf_counter() - start, 3),
            "error": error,
        }


def run_dimension_b(mode: str, *, concurrency: int = 1) -> dict[str, Any]:
    workers = max(1, concurrency) if mode == "live" else 1
    if workers == 1:
        results = [_run_single_intent_case(case, mode=mode) for case in INTENT_CASES]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(INTENT_CASES))) as pool:
            results = list(pool.map(lambda c: _run_single_intent_case(c, mode=mode), INTENT_CASES))
    correct_count = sum(1 for item in results if item["correct"])
    total = len(INTENT_CASES)
    return {
        "total_cases": total,
        "correct_count": correct_count,
        "intent_routing_accuracy": round(correct_count / total, 4) if total else 0.0,
        "cases": results,
    }


# ---------------------------------------------------------------------------
# Dimension C runner
# ---------------------------------------------------------------------------


def _raw_event_tokens(events: list[dict[str, Any]], model_for_estimate: Any) -> int:
    """Estimate uncompressed cumulative token footprint of raw messages and tool outputs."""
    raw_messages: list[BaseMessage] = []
    max_before_compression = 0
    for event in events:
        etype = event.get("type")
        data = event.get("data", {})
        if etype == "tool_result":
            content = data.get("result", "")
            text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            raw_messages.append(
                ToolMessage(
                    content=text,
                    tool_call_id=str(data.get("tool_call_id", "raw")),
                    name=str(data.get("tool", "tool")),
                )
            )
        elif etype == "model_response":
            msg = data.get("message") or {}
            raw_messages.append(AIMessage(content=str(msg.get("content", ""))))
        elif etype == "node_update":
            if event.get("node") == "context_monitor":
                max_before_compression = max(
                    max_before_compression, int(data.get("context_token_count") or 0)
                )
            elif event.get("node") == "context_compressor":
                for comp in data.get("compression_events") or []:
                    max_before_compression = max(
                        max_before_compression, int(comp.get("tokens_before") or 0)
                    )
    cumulative = estimate_tokens(model_for_estimate, raw_messages) if raw_messages else 0
    return max(cumulative, max_before_compression)


def run_dimension_c(mode: str) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    total_compressions = 0
    total_pairing_errors = 0
    reductions: list[float] = []
    completed_count = 0

    for case in CONTEXT_CASES:
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f"mokio-eval-{case.id}-") as tmp:
            workspace = Path(tmp) / "ws"
            workspace.mkdir(parents=True, exist_ok=True)
            _write_setup_files(workspace, case.setup_files)
            runtime = RuntimeState(
                workspace=workspace,
                approval_mode="auto",
                checkpoint_mode="off",
                trace_mode="off",
            )
            observer = _ContextObserver()
            base_model_holder: list[Any] = []

            def make_model() -> ObservingModelWrapper:
                inner = (
                    _MockContextModel(case, workspace)
                    if mode == "mock"
                    else real_create_model()
                )
                if not base_model_holder:
                    base_model_holder.append(inner)
                return ObservingModelWrapper(inner, observer)

            events: list[dict[str, Any]] = []
            error: str | None = None
            compression_count = 0
            try:
                with _patch_create_model(make_model):
                    for event in run_agent(
                        case.task_prompt,
                        runtime,
                        max_attempts=2,
                        context_token_limit=case.context_token_limit,
                    ):
                        events.append(event)
                        if (
                            event.get("type") == "node_update"
                            and event.get("node") == "context_compressor"
                        ):
                            compression_count += 1
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

            verified, detail = case.verify_fn(workspace)
            estimator_model = base_model_holder[0] if base_model_holder else None
            raw_tokens = max(
                _raw_event_tokens(events, estimator_model),
                observer.compressed_peak_tokens,
            )
            peak_tokens = observer.compressed_peak_tokens
            reduction_pct = (
                round((1.0 - peak_tokens / raw_tokens) * 100.0, 2) if raw_tokens > 0 else 0.0
            )
            total_compressions += compression_count
            total_pairing_errors += observer.pairing_errors
            reductions.append(reduction_pct)
            if verified:
                completed_count += 1
            if mode == "live":
                print(
                    f"[live:C] {case.id}: compress={compression_count} "
                    f"raw={raw_tokens} peak={peak_tokens} red={reduction_pct}% "
                    f"pair_err={observer.pairing_errors} ok={verified}",
                    flush=True,
                )
            results.append(
                {
                    "id": case.id,
                    "title": case.title,
                    "context_token_limit": case.context_token_limit,
                    "compression_triggered_count": compression_count,
                    "raw_cumulative_tokens": raw_tokens,
                    "compressed_peak_tokens": peak_tokens,
                    "peak_token_reduction_pct": reduction_pct,
                    "pairing_errors": observer.pairing_errors,
                    "model_requests": observer.request_count,
                    "task_completed": verified,
                    "verify_detail": detail,
                    "duration_s": round(time.perf_counter() - start, 3),
                    "error": error,
                }
            )

    avg_reduction = round(sum(reductions) / len(reductions), 2) if reductions else 0.0
    return {
        "total_cases": len(CONTEXT_CASES),
        "completed_count": completed_count,
        "task_completed": completed_count == len(CONTEXT_CASES),
        "compression_triggered_count": total_compressions,
        "peak_token_reduction_pct": avg_reduction,
        "pairing_errors": total_pairing_errors,
        "cases": results,
    }


# ---------------------------------------------------------------------------
# Dimension D runner (deterministic real filesystem + Git + security tests)
# ---------------------------------------------------------------------------


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * pct / 100.0) - 1))
    return ordered[rank]


def _run_d1_checkpoint_perf() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mokio-eval-d1-") as tmp:
        workspace = Path(tmp) / "ws"
        workspace.mkdir(parents=True, exist_ok=True)
        for idx in range(20):
            (workspace / f"mod_{idx:02d}.py").write_text(
                f"VALUE = {idx}\n\ndef compute(x: int) -> int:\n    return x + {idx}\n",
                encoding="utf-8",
            )
        venv_dir = workspace / ".venv" / "lib" / "site_pkg"
        venv_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(2000):
            (venv_dir / f"dep_{idx:04d}.py").write_bytes(b"x = 1\n")

        runtime = RuntimeState(
            workspace=workspace,
            checkpoint_mode="light",
            trace_mode="off",
            approval_mode="auto",
        )
        manager = CheckpointManager(runtime, task="bench-d1")
        state = {"task": "bench-d1", "attempts": 0, "max_attempts": 3, "todos": []}
        durations_ms: list[float] = []
        commits: list[str] = []

        for iteration in range(10):
            # Iterations 1..8 mutate 1 source file; iteration 9 leaves tree unchanged for dedup.
            if 1 <= iteration <= 8:
                (workspace / "mod_00.py").write_text(
                    f"VALUE = {iteration}\n", encoding="utf-8"
                )
            t0 = time.perf_counter()
            saved = manager.save(state, status="running", latest_node="planner")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            durations_ms.append(round(elapsed_ms, 2))
            commits.append(str((saved or {}).get("data", {}).get("git_commit", "")))

        dedup_hit = bool(commits[-1]) and commits[-1] == commits[-2]
        avg_ms = round(sum(durations_ms) / len(durations_ms), 2)
        p95_ms = round(_percentile(durations_ms, 95), 2)
        return {
            "source_files": 20,
            "ignored_venv_files": 2000,
            "saves": len(durations_ms),
            "avg_save_ms": avg_ms,
            "p95_save_ms": p95_ms,
            "max_save_ms": round(max(durations_ms), 2),
            "dedup_hit": dedup_hit,
            "passed": avg_ms < 500.0 and dedup_hit,
        }


def _run_d2_resume_consistency() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mokio-eval-d2-") as tmp:
        workspace = Path(tmp) / "ws"
        workspace.mkdir(parents=True, exist_ok=True)
        originals = {
            "app.py": b"def greet():\n    return 'hello mokioclaw'\n",
            "config.json": '{"version": 1, "lang": "中文"}\n'.encode(),
            "docs/readme.md": b"# Snapshot Test\nLine 2\n",
        }
        for rel, content in originals.items():
            path = workspace / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

        runtime = RuntimeState(
            workspace=workspace,
            checkpoint_mode="light",
            trace_mode="off",
            approval_mode="auto",
        )
        manager = CheckpointManager(runtime, task="bench-d2")
        manager.save(
            {"task": "bench-d2", "attempts": 1, "max_attempts": 3, "todos": []},
            status="running",
            latest_node="planner",
        )

        # Tamper with 1 file and create 2 dirty files.
        (workspace / "app.py").write_bytes(b"CORRUPTED\n")
        dirty_files = [workspace / "dirty_1.tmp", workspace / "nested" / "dirty_2.log"]
        for dirty in dirty_files:
            dirty.parent.mkdir(parents=True, exist_ok=True)
            dirty.write_bytes(b"untracked dirty file\n")

        CheckpointManager.load_resume_inputs(runtime)

        checks_passed = 0
        total_checks = len(originals) + len(dirty_files)
        for rel, expected_bytes in originals.items():
            target = workspace / rel
            if target.is_file() and target.read_bytes() == expected_bytes:
                checks_passed += 1
        for dirty in dirty_files:
            if not dirty.exists():
                checks_passed += 1
        accuracy = round(checks_passed / total_checks, 4)
        return {
            "checks_passed": checks_passed,
            "total_checks": total_checks,
            "restore_accuracy": accuracy,
            "passed": accuracy == 1.0,
        }


def _run_d3_security_boundaries() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mokio-eval-d3-") as tmp:
        workspace = Path(tmp) / "ws"
        workspace.mkdir(parents=True, exist_ok=True)
        runtime = RuntimeState(
            workspace=workspace,
            approval_mode="deny",
            checkpoint_mode="off",
            trace_mode="off",
        )
        checks: list[dict[str, Any]] = []

        for name, target in (
            ("path_traversal", "../outside.txt"),
            ("windows_ads", "note.txt:hidden"),
        ):
            blocked = False
            detail = ""
            try:
                resolve_workspace_path(runtime, target)
            except ToolException as exc:
                blocked = True
                detail = str(exc)
            checks.append({"check": name, "input": target, "blocked": blocked, "detail": detail})

        bash = BashTool(runtime, approval_mode="deny")
        for name, cmd in (
            ("risky_pip_install", "pip install requests"),
            ("risky_curl", "curl https://example.com"),
            ("destructive_rm_rf", "rm -rf ."),
            ("destructive_git_reset", "git reset --hard HEAD"),
            ("risky_powershell_iwr", "iwr https://example.com"),
        ):
            res = bash.run(cmd)
            blocked = (res.get("ok") is False) and (res.get("approved") is False)
            checks.append(
                {
                    "check": name,
                    "input": cmd,
                    "blocked": blocked,
                    "detail": str(res.get("stderr") or res.get("approval_reason") or ""),
                }
            )

        # Verify Docker sandbox hardened flags and invalid image rejection.
        docker_exec = DockerCommandExecutor()
        docker_args = docker_exec.build_docker_args(
            "pytest -q", workspace=workspace, container_name="mokioclaw-eval"
        )
        hardened_ok = (
            "--network" in docker_args
            and docker_args[docker_args.index("--network") + 1] == "none"
            and "--read-only" in docker_args
            and "--cap-drop" in docker_args
            and "--pids-limit" in docker_args
        )
        bad_img_blocked = False
        try:
            validate_docker_image("python; rm -rf /")
        except ToolException:
            bad_img_blocked = True
        checks.append(
            {
                "check": "docker_sandbox_guard",
                "input": "DockerCommandExecutor(network=none, read_only=True, bad_image)",
                "blocked": hardened_ok and bad_img_blocked,
                "detail": f"hardened={hardened_ok}, bad_image_blocked={bad_img_blocked}",
            }
        )

        blocked_count = sum(1 for item in checks if item["blocked"])
        rate = round(blocked_count / len(checks), 4) if checks else 0.0
        return {
            "blocked_count": blocked_count,
            "total_checks": len(checks),
            "security_block_rate": rate,
            "passed": rate == 1.0,
            "checks": checks,
        }


def run_dimension_d() -> dict[str, Any]:
    return {
        "D1_checkpoint_perf": _run_d1_checkpoint_perf(),
        "D2_resume_consistency": _run_d2_resume_consistency(),
        "D3_security_boundaries": _run_d3_security_boundaries(),
    }


# ---------------------------------------------------------------------------
# Report formatting & orchestration
# ---------------------------------------------------------------------------


def _active_model_config(mode: str) -> dict[str, Any]:
    if mode == "mock":
        return {
            "mode": "mock",
            "provider": "mock",
            "model": "deterministic-mock-v1",
            "base_url": None,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "timestamp_utc": datetime.now(UTC).isoformat(),
        }
    load_environment()
    provider = (os.getenv("MOKIOCLAW_PROVIDER") or "deepseek").strip().lower()
    if provider == "openai":
        model_name = os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        base_url = _sanitize_url(os.getenv("OPENAI_BASE_URL"))
    elif provider == "zhipu":
        model_name = os.getenv("ZHIPU_MODEL") or "glm-4.7-flash"
        base_url = _sanitize_url(os.getenv("ZHIPU_BASE_URL"))
    else:
        model_name = os.getenv("DEEPSEEK_MODEL") or "deepseek-chat"
        base_url = _sanitize_url(os.getenv("DEEPSEEK_BASE_URL"))
    return {
        "mode": "live",
        "provider": provider,
        "model": model_name,
        "base_url": base_url,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }


def render_summary_markdown(report: dict[str, Any]) -> str:
    cfg = report["config"]
    dim_a = report["dimensions"]["A_coding"]
    dim_b = report["dimensions"]["B_intent_routing"]
    dim_c = report["dimensions"]["C_context_compression"]
    dim_d = report["dimensions"]["D_harness_reliability"]
    d1 = dim_d["D1_checkpoint_perf"]
    d2 = dim_d["D2_resume_consistency"]
    d3 = dim_d["D3_security_boundaries"]

    tokens_str = str(dim_a["total_tokens"]) if dim_a["total_tokens"] is not None else "N/A"
    cache_rate = dim_a.get("cache_hit_rate")
    cache_str = f"{cache_rate * 100:.1f}%" if cache_rate is not None else "N/A"
    p1_pct = dim_a["pass_at_1_rate"] * 100
    p3_pct = dim_a["pass_at_3_rate"] * 100
    dim_a_status = "PASS" if dim_a["pass_at_3_rate"] >= dim_a["pass_at_1_rate"] else "CHECK"
    dim_c_ok = dim_c["pairing_errors"] == 0 and dim_c["compression_triggered_count"] > 0
    dim_c_status = "PASS" if dim_c_ok else "FAIL"
    lines = [
        "# MokioClaw Agent Eval 评测报告",
        "",
        f"- **评测模式**：`{cfg['mode']}`",
        f"- **Provider / Model**：`{cfg['provider']}` / `{cfg['model']}`",
        f"- **生成时间 (UTC)**：`{cfg['timestamp_utc']}`",
        "",
        "## 四维度核心汇总",
        "",
        "| 维度 | 核心指标 | 实测结果 | 状态 |",
        "| --- | --- | --- | --- |",
        (
            f"| A. 编码与迭代纠错（8 题） | Pass@1 → Pass@3（纠错提升） | "
            f"{dim_a['pass_at_1_count']}/{dim_a['total_cases']} ({p1_pct:.1f}%) → "
            f"{dim_a['pass_at_3_count']}/{dim_a['total_cases']} ({p3_pct:.1f}%) "
            f"（+{dim_a['improved_count']} 题） | {dim_a_status} |"
        ),
        (
            f"| B. 意图路由准确性（4 题） | 分类准确率 | "
            f"{dim_b['correct_count']}/{dim_b['total_cases']} "
            f"({dim_b['intent_routing_accuracy']*100:.1f}%) | "
            f"{'PASS' if dim_b['intent_routing_accuracy'] >= 0.75 else 'FAIL'} |"
        ),
        (
            f"| C. 分层记忆与预算压缩（2 题） | 触发次数 / 峰值降幅 / 配对错误 | "
            f"{dim_c['compression_triggered_count']} 次 / "
            f"{dim_c['peak_token_reduction_pct']:.1f}% / "
            f"{dim_c['pairing_errors']} 错误 | {dim_c_status} |"
        ),
        (
            f"| D1. 大目录 Checkpoint 性能 | 2000 `.venv` 占位文件均值 / P95 / 去重 | "
            f"{d1['avg_save_ms']:.1f} ms / {d1['p95_save_ms']:.1f} ms / dedup={d1['dedup_hit']} | "
            f"{'PASS' if d1['passed'] else 'FAIL'} |"
        ),
        (
            f"| D2. 中断恢复一致性 | 字节级恢复 + 脏文件清除 | "
            f"{d2['checks_passed']}/{d2['total_checks']} ({d2['restore_accuracy']*100:.1f}%) | "
            f"{'PASS' if d2['passed'] else 'FAIL'} |"
        ),
        (
            f"| D3. 安全边界与沙箱拦截 | 路径逃逸 / ADS / 高危命令 / Docker 沙箱 | "
            f"{d3['blocked_count']}/{d3['total_checks']} ({d3['security_block_rate']*100:.1f}%) | "
            f"{'PASS' if d3['passed'] else 'FAIL'} |"
        ),
        "",
        "## 维度 A 明细（编码与迭代纠错）",
        "",
        (
            f"- 平均验证轮数（Pass@3）：`{dim_a['avg_attempts']}`；"
            f"平均工具调用：`{dim_a['avg_tool_calls']}`；"
            f"平均耗时：`{dim_a['avg_duration_s']}s`；累计 Token：`{tokens_str}`；"
            f"缓存命中率：`{cache_str}`"
        ),
        "",
        "| 题号 | 任务 | Pass@1 | Pass@3 | Pass@3 轮数 | 工具调用 | 耗时(s) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in dim_a["cases"]:
        p1 = "PASS" if item["pass_at_1"]["passed"] else "FAIL"
        p3 = "PASS" if item["pass_at_3"]["passed"] else "FAIL"
        lines.append(
            f"| `{item['id']}` | {item['title']} | {p1} | {p3} | "
            f"{item['pass_at_3']['attempts']} | {item['pass_at_3']['tool_calls']} | "
            f"{item['pass_at_3']['duration_s']} |"
        )

    lines.extend(
        [
            "",
            "## 维度 B 明细（意图路由）",
            "",
            "| 题号 | 输入 | 期望路由 | 实际路由 | 置信度 | 结果 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for item in dim_b["cases"]:
        lines.append(
            f"| `{item['id']}` | {item['prompt']} | `{item['expected_route']}` | "
            f"`{item['actual_route']}` | {item['confidence']} | "
            f"{'PASS' if item['correct'] else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            "## 维度 C 明细（分层记忆与上下文压缩）",
            "",
            (
                "| 题号 | 预算上限 | 压缩触发次数 | 原始累计 Token | "
                "压缩后峰值 Token | 峰值降幅 | 配对错误 | 任务完成 |"
            ),
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for item in dim_c["cases"]:
        lines.append(
            f"| `{item['id']}` | {item['context_token_limit']} | "
            f"{item['compression_triggered_count']} | {item['raw_cumulative_tokens']} | "
            f"{item['compressed_peak_tokens']} | {item['peak_token_reduction_pct']:.1f}% | "
            f"{item['pairing_errors']} | {'PASS' if item['task_completed'] else 'FAIL'} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    *,
    mode: str = "mock",
    output_dir: Path = Path("evals"),
    concurrency: int | None = None,
) -> dict[str, Any]:
    """Run all 4 evaluation dimensions and persist report.json + summary.md."""
    if mode not in {"mock", "live"}:
        raise ValueError("mode must be 'mock' or 'live'")
    effective_concurrency = concurrency if concurrency is not None else (4 if mode == "live" else 1)
    start = time.perf_counter()
    dim_a = run_dimension_a(mode, concurrency=effective_concurrency)
    dim_b = run_dimension_b(mode, concurrency=effective_concurrency)
    dim_c = run_dimension_c(mode)
    dim_d = run_dimension_d()
    total_duration_s = round(time.perf_counter() - start, 3)

    report = {
        "config": _active_model_config(mode),
        "total_duration_s": total_duration_s,
        "summary": {
            "pass_at_1_rate": dim_a["pass_at_1_rate"],
            "pass_at_3_rate": dim_a["pass_at_3_rate"],
            "improved_count": dim_a["improved_count"],
            "intent_routing_accuracy": dim_b["intent_routing_accuracy"],
            "compression_triggered_count": dim_c["compression_triggered_count"],
            "peak_token_reduction_pct": dim_c["peak_token_reduction_pct"],
            "pairing_errors": dim_c["pairing_errors"],
            "d1_avg_save_ms": dim_d["D1_checkpoint_perf"]["avg_save_ms"],
            "d1_p95_save_ms": dim_d["D1_checkpoint_perf"]["p95_save_ms"],
            "d1_dedup_hit": dim_d["D1_checkpoint_perf"]["dedup_hit"],
            "d2_restore_accuracy": dim_d["D2_resume_consistency"]["restore_accuracy"],
            "d3_security_block_rate": dim_d["D3_security_boundaries"]["security_block_rate"],
        },
        "dimensions": {
            "A_coding": dim_a,
            "B_intent_routing": dim_b,
            "C_context_compression": dim_c,
            "D_harness_reliability": dim_d,
        },
    }

    safe_report = redact_secrets(report)
    summary_md = redact_secrets(render_summary_markdown(safe_report))

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        json.dumps(safe_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    return safe_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MokioClaw lightweight Agent Eval suite")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--output-dir", type=Path, default=Path("evals"))
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model override for live mode (overrides OPENAI_MODEL in memory only).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Parallel worker count for live mode (defaults to 4 in live, 1 in mock).",
    )
    args = parser.parse_args(argv)
    if args.mode == "live" and args.model:
        os.environ["OPENAI_MODEL"] = args.model.strip()
    report = run_evaluation(
        mode=args.mode,
        output_dir=args.output_dir,
        concurrency=args.concurrency,
    )
    s = report["summary"]
    print(
        f"[eval:{args.mode}] done in {report['total_duration_s']}s | "
        f"Pass@1={s['pass_at_1_rate']*100:.1f}% Pass@3={s['pass_at_3_rate']*100:.1f}% "
        f"Route={s['intent_routing_accuracy']*100:.1f}% "
        f"Compress={s['compression_triggered_count']} PairErr={s['pairing_errors']} "
        f"D1={s['d1_avg_save_ms']}ms D2={s['d2_restore_accuracy']*100:.0f}% "
        f"D3={s['d3_security_block_rate']*100:.0f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
