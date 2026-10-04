import os
from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_deepseek import ChatDeepSeek

from .config import load_environment


class DeepSeekChatModel(ChatDeepSeek):
    """Preserve reasoning_content on requests as well as responses.

    langchain-deepseek 1.1.1 reads this field but its OpenAI message serializer
    omits it on subsequent tool calls, which breaks DeepSeek thinking mode.
    """

    def _get_request_payload(
        self, input_: LanguageModelInput, *, stop: list[str] | None = None, **kwargs: Any
    ) -> dict:
        messages = self._convert_input(input_).to_messages()
        payload = super()._get_request_payload(messages, stop=stop, **kwargs)
        for source, target in zip(messages, payload["messages"], strict=True):
            if isinstance(source, AIMessage):
                reasoning = source.additional_kwargs.get("reasoning_content")
                if reasoning is not None:
                    target["reasoning_content"] = reasoning
        return payload


def create_model() -> ChatDeepSeek:
    """Create a DeepSeek model, preserving provider-specific tool-call message fields."""
    load_environment()
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key or api_key == "your-deepseek-api-key":
        raise ValueError(
            "Set DEEPSEEK_API_KEY in your .env file or environment first. "
            "Create a key at https://platform.deepseek.com/api_keys."
        )
    thinking = (os.getenv("DEEPSEEK_THINKING") or "disabled").strip().lower()
    if thinking not in {"enabled", "disabled"}:
        raise ValueError("DEEPSEEK_THINKING must be 'enabled' or 'disabled'.")
    return DeepSeekChatModel(
        model=os.getenv("DEEPSEEK_MODEL") or "deepseek-flash",
        api_key=api_key,
        api_base=os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com",
        extra_body={"thinking": {"type": thinking}},
        timeout=120,
        max_retries=2,
    )
