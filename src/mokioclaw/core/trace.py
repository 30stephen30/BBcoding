"""Record observable execution events and bounded, human-readable timelines."""

import json
import os
import re
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

VALID_TRACE_MODES = {"on", "off"}
_SECRET_FIELDS = {
    "api_key", "openai_api_key", "deepseek_api_key", "zhipu_api_key", "tavily_api_key",
    "authorization", "password", "secret", "access_token", "refresh_token",
}


def normalize_trace_mode(mode: str | None) -> str:
    """Default missing or invalid modes to on."""
    normalized = mode.strip().lower() if mode is not None else "on"
    return normalized if normalized in VALID_TRACE_MODES else "on"


def _serialize(value: Any) -> Any:
    """Copy observable fields and redact credentials without mutating source data."""
    if isinstance(value, BaseMessage):
        fields = {"role": value.type, "content": value.text, "id": value.id}
        if isinstance(value, AIMessage):
            fields.update(tool_calls=value.tool_calls, token_usage=value.usage_metadata)
        if isinstance(value, ToolMessage):
            fields.update(tool_call_id=value.tool_call_id, tool_status=value.status)
        return _serialize(fields)
    if isinstance(value, Path):
        return _serialize(str(value))
    if isinstance(value, dict):
        return {
            str(key): "[REDACTED]" if str(key).lower() in _SECRET_FIELDS else _serialize(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_serialize(item) for item in value]
    if isinstance(value, str):
        for variable in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "ZHIPU_API_KEY", "TAVILY_API_KEY"):
            secret = os.getenv(variable, "").strip()
            if secret:
                value = value.replace(secret, "[REDACTED]")
    return value


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()


def _summary(event: dict) -> str:
    data = event.get("data", event)
    call = data.get("tool_call", {})
    result = data.get("result", {})
    detail = data.get("error") or data.get("summary") or data.get("status") or ""
    if event["type"] in {"tool_call", "tool_start"}:
        detail = call.get("name", data.get("tool", ""))
    elif event["type"] == "tool_result":
        outcome = result.get("ok") if isinstance(result, dict) else None
        detail = f"{data.get('tool', '')}: ok={outcome}, status={data.get('tool_status', '')}"
    elif event["type"] == "handoff":
        detail = f"{data.get('from', '')} → {data.get('to', '')}"
    return str(detail).replace("\n", " ").replace("\r", " ")[:300]


def build_timeline_markdown(payload: dict) -> str:
    """Render the retained head and tail, with an explicit gap for omitted events."""
    lines = [
        "# Execution timeline", "", f"Trace: `{payload['trace_id']}`", "",
        f"Task: {payload['task']}", "", f"Status: {payload['status']}", "",
        f"Started: {payload['started_at']}", f"Ended: {payload['ended_at']}",
        f"Duration: {payload['duration_ms']:.2f} ms", "",
        f"Node visits: {json.dumps(payload['node_visits'], ensure_ascii=False)}",
        f"Tool calls: {payload['tool_calls']} (failed: {payload['failed_tool_calls']})",
        f"Approvals: {payload['approval_count']}; checkpoints: {payload['checkpoint_count']}; "
        f"handoffs: {payload['handoff_count']}", "", "## Events", "",
    ]
    groups = [payload["timeline_head"], payload["timeline_tail"]]
    for index, entries in enumerate(groups):
        if index and payload["timeline_omitted"]:
            lines.extend([f"... {payload['timeline_omitted']} events omitted ...", ""])
        for entry in entries:
            lines.append(
                f"- {entry['sequence']}. {entry['timestamp']} — "
                f"{entry['type']} / {entry['node']}: {entry['summary']}"
            )
    lines.extend(["", "Full events are available in `events.jsonl`.", ""])
    return "\n".join(lines)


class TraceRecorder:
    def __init__(self, runtime, task=""):
        self.workspace = runtime.workspace
        self.mode = normalize_trace_mode(runtime.trace_mode)
        self.trace_id = runtime.trace_id or f"trace-{uuid4().hex}"
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", self.trace_id):
            raise ValueError("trace_id allows only letters, numbers, underscores, and hyphens")
        self.root = self.workspace / ".mokioclaw" / "traces" / self.trace_id
        self.task = task
        self.node_visits: dict[str, int] = {}
        self.tool_calls = 0
        self.failed_tool_calls = 0
        self.approval_count = 0
        self.checkpoint_count = 0
        self.handoff_count = 0
        self.started_at: str | None = None
        self._started_clock = 0.0
        self._head: list[dict] = []
        self._tail: deque[dict] = deque(maxlen=80)
        self._event_count = 0
        self._ended: dict | None = None

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def _validate_root(self) -> None:
        if not self.root.resolve().is_relative_to(self.workspace):
            raise ValueError("Trace directory is outside workspace")
        for path in [self.root, self.root.parent, self.root.parent.parent, *self.root.glob("*")]:
            if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                raise ValueError(f"Unsafe trace path: {path}")

    def _record(self, event: dict) -> None:
        if self.started_at is None:
            raise RuntimeError("TraceRecorder.start must be called before recording events")
        if self._ended is not None:
            raise RuntimeError("TraceRecorder has already ended")
        self._validate_root()
        record = _serialize(event)
        record.update(sequence=self._event_count + 1, timestamp=_timestamp())
        with (self.root / "events.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._event_count += 1
        entry = {
            "sequence": record["sequence"], "timestamp": record["timestamp"],
            "type": record["type"], "node": record.get("node", "workflow"),
            "summary": _summary(record),
        }
        if len(self._head) < 20:
            self._head.append(entry)
        else:
            self._tail.append(entry)

    def start(self, inputs, *, resumed=False, resume_event=None):
        """Begin a fresh trace; explicit IDs never overwrite an existing trace."""
        if not self.enabled:
            return
        if self.started_at is not None:
            raise RuntimeError("TraceRecorder has already started")
        self._validate_root()
        self.root.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents accidentally mixing multiple runs under one ID.
        with (self.root / "events.jsonl").open("x", encoding="utf-8"):
            pass
        self.task = inputs.get("task", self.task)
        self.started_at = _timestamp()
        self._started_clock = time.perf_counter()
        self._record({
            "type": "run_start", "node": "workflow",
            "data": {"task": self.task, "workspace": str(self.workspace),
                     "inputs": {key: value for key, value in inputs.items() if key != "runtime"},
                     "resumed": resumed, "resume_event": resume_event},
        })

    def record_custom_event(self, event):
        """Record raw or frontend-normalized events and update execution counters."""
        if not self.enabled:
            return
        normalized = dict(event)
        normalized["type"] = event.get("type", event.get("event", "custom"))
        self._record(normalized)
        event_type = normalized["type"]
        data = event.get("data", event)
        if event_type in {"tool_call", "tool_start"}:
            self.tool_calls += 1
        elif event_type == "tool_result":
            result = data.get("result", data)
            if isinstance(result, str):
                try:
                    result = json.loads(result)
                except ValueError:
                    pass
            message = data.get("message")
            if isinstance(message, ToolMessage):
                try:
                    result = json.loads(message.content) if isinstance(message.content, str) else {}
                except ValueError:
                    result = {}
            failed = (
                (isinstance(result, dict) and result.get("ok") is False)
                or data.get("tool_status") == "error"
                or (isinstance(message, ToolMessage) and message.status == "error")
            )
            if failed:
                self.failed_tool_calls += 1
            if isinstance(result, dict) and result.get("requires_approval"):
                self.approval_count += 1
        elif event_type == "handoff":
            self.handoff_count += 1
        elif event_type == "checkpoint_saved":
            self.checkpoint_count += 1

    def record_graph_update(self, event):
        if not self.enabled:
            return
        if "type" not in event and "event" not in event:
            for node, update in event.items():
                self.record_graph_update({"type": "node_update", "node": node, "data": update})
            return
        self._record(event)
        node = event.get("node", "workflow")
        self.node_visits[node] = self.node_visits.get(node, 0) + 1

    def end(self, *, status, latest_node, final_state) -> dict | None:
        """Finalize the trace and return its overview; repeated calls are idempotent."""
        if not self.enabled:
            return None
        if self._ended is not None:
            return self._ended
        self._record({
            "type": "run_end", "node": latest_node or "workflow",
            "data": {"status": status, "final_state": {
                key: value for key, value in final_state.items() if key != "runtime"
            }},
        })
        payload = _serialize({
            "trace_id": self.trace_id, "task": self.task, "status": status,
            "started_at": self.started_at, "ended_at": _timestamp(),
            "duration_ms": (time.perf_counter() - self._started_clock) * 1000,
            "latest_node": latest_node, "node_visits": dict(self.node_visits),
            "tool_calls": self.tool_calls, "failed_tool_calls": self.failed_tool_calls,
            "approval_count": self.approval_count, "checkpoint_count": self.checkpoint_count,
            "handoff_count": self.handoff_count, "event_count": self._event_count,
            "timeline_head": list(self._head), "timeline_tail": list(self._tail),
            "timeline_omitted": max(0, self._event_count - len(self._head) - len(self._tail)),
        })
        temporary = self.root / "trace.tmp"
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.root / "trace.json")
        (self.root / "timeline.md").write_text(build_timeline_markdown(payload), encoding="utf-8")
        self._ended = payload
        return payload
