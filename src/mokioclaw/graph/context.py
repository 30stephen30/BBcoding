"""Bound actual model requests, including calls made inside specialist loops."""

import json
from copy import deepcopy
from typing import Any

from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage

DEFAULT_CONTEXT_TOKEN_LIMIT = 400000


def estimate_tokens(model: Any, messages: list[BaseMessage]) -> int:
    try:
        count = model.get_num_tokens_from_messages(messages)
        if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
            return count
    except Exception:
        pass
    # UTF-8 bytes are a conservative fallback for Chinese, code and escaped JSON.
    return sum(len(message.model_dump_json().encode("utf-8")) + 256 for message in messages)


def _shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = "\n... [context truncated; inspect workspace files for full content] ...\n"
    remaining = max(0, limit - len(marker))
    head = (remaining + 1) // 2
    tail = remaining // 2
    return text[:head] + marker + (text[-tail:] if tail else "")


def _bound_value(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return _shorten(value, limit)
    if isinstance(value, list):
        return [_bound_value(item, limit) for item in value]
    if isinstance(value, dict):
        return {key: _bound_value(item, limit) for key, item in value.items()}
    return value


def _max_text_length(value: Any) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, list):
        return max((_max_text_length(item) for item in value), default=0)
    if isinstance(value, dict):
        return max((_max_text_length(item) for item in value.values()), default=0)
    return 0


def bounded_transcript(messages: list[BaseMessage], *, limit: int = 4000) -> list[dict]:
    """Keep chronological findings without recursively embedding prior prompt snapshots."""
    records = []
    for message in messages:
        if isinstance(message, SystemMessage):
            continue
        content = message.content
        if isinstance(content, str):
            try:
                payload = json.loads(content)
            except (ValueError, TypeError):
                payload = None
            if isinstance(payload, dict) and "memory" in payload:
                # These are runtime-generated inputs; durable state is supplied separately.
                content = json.dumps(
                    {key: payload[key] for key in ("task", "instruction") if key in payload},
                    ensure_ascii=False,
                )
        record = {"role": message.type, "content": _bound_value(content, limit)}
        calls = getattr(message, "tool_calls", None)
        if calls:
            record["tool_calls"] = _bound_value(calls, limit)
        if isinstance(message, ToolMessage):
            record.update(tool_call_id=message.tool_call_id, status=message.status)
        records.append(record)
    return records


def fit_messages(
    model: Any, messages: list[BaseMessage], *, token_limit: int = DEFAULT_CONTEXT_TOKEN_LIMIT
) -> list[BaseMessage]:
    """Reserve output/schema headroom and trim old exchanges without breaking tool pairs."""
    if token_limit < 1:
        raise ValueError("context_token_limit must be >= 1")
    budget = max(1, token_limit * 4 // 5)
    if estimate_tokens(model, messages) <= budget:
        return messages
    fitted = deepcopy(messages)
    # Preserve the system prompt, task input, and latest complete tool exchange.
    while len(fitted) > 3 and estimate_tokens(model, fitted) > budget:
        start = next(
            (
                index
                for index, message in enumerate(fitted)
                if index >= 2 and not isinstance(message, SystemMessage)
            ),
            None,
        )
        if start is None:
            break
        end = start + 1
        while end < len(fitted) and isinstance(fitted[end], ToolMessage):
            end += 1
        if end == len(fitted):
            break
        del fitted[start:end]
    while estimate_tokens(model, fitted) > budget:
        candidates = [
            (len(message.content), index)
            for index, message in enumerate(fitted)
            if not isinstance(message, SystemMessage)
            and isinstance(message.content, str)
            and len(message.content) > 256
        ]
        if not candidates:
            raise ValueError(
                "Model request cannot fit context_token_limit; reduce task/tool inputs"
            )
        _, index = max(candidates)
        content = fitted[index].content
        try:
            payload = json.loads(content)
        except ValueError:
            payload = None
        if isinstance(payload, (dict, list)):
            bounded = _bound_value(payload, max(128, _max_text_length(payload) // 2))
            shortened = json.dumps(bounded, ensure_ascii=False)
            if len(shortened) >= len(content):
                raise ValueError("Structured model input cannot fit context_token_limit")
        else:
            shortened = _shorten(content, max(128, len(content) // 2))
        fitted[index] = fitted[index].model_copy(update={"content": shortened})
    return fitted
