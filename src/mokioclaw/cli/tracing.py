"""Render observable agent events without changing the messages sent to the model."""

import json
import os
from dataclasses import dataclass
from typing import Any

import typer
from langchain_core.messages import BaseMessage

_SECRET_FIELDS = {
    "api_key",
    "openai_api_key",
    "deepseek_api_key",
    "authorization",
    "password",
    "secret",
    "access_token",
    "refresh_token",
}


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
        for variable in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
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

    def __post_init__(self) -> None:
        if self.char_limit < 0:
            raise ValueError("trace_limit must be >= 0")

    def emit(self, title: str, data: Any = None) -> None:
        """Print immediately to stderr; char_limit=0 disables display truncation."""
        if not self.enabled:
            return
        typer.echo(f"\n{title}", err=True)
        if data is None:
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
        typer.echo(rendered, err=True)
