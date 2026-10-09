"""Render observable agent events without changing the messages sent to the model."""

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO
from uuid import uuid4

import typer
from langchain_core.messages import BaseMessage

from mokioclaw.core.agent import AgentEvent

_SECRET_FIELDS = {
    "api_key",
    "openai_api_key",
    "deepseek_api_key",
    "zhipu_api_key",
    "tavily_api_key",
    "authorization",
    "password",
    "secret",
    "access_token",
    "refresh_token",
}


def default_log_path() -> Path:
    """Give each run its own file in the launch directory's logs folder."""
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return Path.cwd() / "logs" / f"mokioclaw-{timestamp}-{uuid4().hex[:8]}.log"


def _redact(value: Any) -> Any:
    """Redact credentials in the display copy; original tool results stay intact."""
    if isinstance(value, dict):
        return {
            key: "[REDACTED]" if str(key).lower() in _SECRET_FIELDS else _redact(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        for variable in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "ZHIPU_API_KEY", "TAVILY_API_KEY"):
            secret = os.getenv(variable, "").strip()
            if secret:
                value = value.replace(secret, "[REDACTED]")
    return value


def describe_messages(messages: list[BaseMessage]) -> list[dict]:
    """Show protocol roles and call IDs rather than dumping the entire context."""
    descriptions = []
    for message in messages:
        description = {"type": type(message).__name__, "role": message.type}
        if call_id := getattr(message, "tool_call_id", None):
            description["tool_call_id"] = call_id
        descriptions.append(description)
    return descriptions


def display_tool_result(content: str | list) -> Any:
    """Render JSON results such as BashTool's stdout/exit_code as a readable object."""
    if isinstance(content, str):
        try:
            decoded = json.loads(content)
            if isinstance(decoded, (dict, list)):
                return decoded
        except (ValueError, TypeError):
            pass
    return content


@dataclass
class ConsoleTrace:
    enabled: bool = True
    char_limit: int = 4000
    stream: TextIO | None = None

    def __post_init__(self) -> None:
        if self.char_limit < 0:
            raise ValueError("trace_limit must be >= 0")

    def emit_event(self, event: AgentEvent) -> None:
        """Render uniform agent events without leaking provider reasoning metadata."""
        kind, node, data = event["type"], event["node"], event["data"]
        label = {
            "planner": "📋 Planner",
            "actor": "🔧 Actor",
            "codeAgent": "🔧 Code Agent",
            "searchAgent": "🔎 Search Agent",
            "verifier": "✅ Verifier" if data.get("passed") else "❌ Verifier",
            "final": "📝 Final",
            "workflow": "[Start]",
        }.get(node, node)
        if node == "verifier" and kind != "node_update":
            label = "Verifier"
        prefix = f"{label} [尝试 {event['attempt']}]"
        if kind == "node_update":
            display = {key: value for key, value in data.items() if key != "messages"}
            if node == "actor":
                display["messages"] = self._message_roles(data.get("messages", []))
            self.emit(f"{prefix} 输出", display)
        elif kind == "start":
            self.emit("[Start] Planner (Search / Code) -> Verifier -> Final", data)
        elif kind == "model_start":
            self.emit(
                f"{prefix} [轮 {event['step']}/{data['max_loops']}] Decision：等待模型",
                {**data, "messages": self._message_roles(data.get("messages", []))},
            )
        elif kind == "model_response":
            message = data["message"]
            invalid = message.get("invalid_tool_calls", [])
            self.emit(
                f"{prefix} [轮 {event['step']}] "
                + ("Error：工具请求参数无效" if invalid else "Decision：模型已返回"),
                {
                    "assistant_text": message["content"],
                    "requested_tools": [call["name"] for call in message.get("tool_calls", [])],
                    "invalid_tool_calls": invalid,
                    "token_usage": message.get("token_usage"),
                },
            )
        elif kind == "tool_start":
            call = data["tool_call"]
            self.emit(
                f"{prefix} [轮 {event['step']}] "
                f"Action {data['action_index']}/{data['action_count']}：执行工具",
                {"tool": call["name"], "tool_call_id": call["id"], "arguments": call["args"]},
            )
        elif kind in {"tool_result", "search_results"}:
            self.emit(f"{prefix} [轮 {event['step']}] Observation：工具返回结果", data)
            self.emit(
                f"{prefix} [轮 {event['step']}] Context：结果已加入下一轮上下文",
                {"appended": "ToolMessage", "tool_call_id": data["tool_call_id"]},
            )
        elif kind == "handoff":
            self.emit(f"{prefix} Handoff：{data['from']} -> {data['to']}", data)
        elif kind == "loop_limit":
            self.emit(f"{prefix} [Stop] 达到节点轮数上限", {"model_calls": event["step"]})
        elif kind == "error":
            self.emit(f"{prefix} [Error] 图执行失败", data)
        elif kind == "final":
            self.emit(f"{prefix} 节点模型摘要", data)
        else:
            self.emit(f"{prefix} {kind}", data)

    @staticmethod
    def _message_roles(messages: list[dict]) -> list[dict]:
        return [
            {key: message[key] for key in ("type", "role", "tool_call_id") if key in message}
            for message in messages
        ]

    def emit(self, title: str, data: Any = None) -> None:
        """Write and flush an event; char_limit=0 keeps its full content."""
        if not self.enabled:
            return
        if self.stream is not None:
            timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
            title = f"[{timestamp}] {title}"
        typer.echo(f"\n{title}", file=self.stream, err=self.stream is None)
        if data is None:
            if self.stream is not None:
                self.stream.flush()
            return
        safe_data = _redact(data)
        rendered = (
            safe_data
            if isinstance(safe_data, str)
            else json.dumps(safe_data, ensure_ascii=False, indent=2, default=str)
        )
        if self.char_limit and len(rendered) > self.char_limit:
            omitted = len(rendered) - self.char_limit
            rendered = (
                rendered[: self.char_limit]
                + f"\n... [显示已截断 {omitted} 字符；--trace-limit 0 可显示全文。"
                "回传模型的原始结果不受影响。]"
            )
        typer.echo(rendered, file=self.stream, err=self.stream is None)
        if self.stream is not None:
            self.stream.flush()
