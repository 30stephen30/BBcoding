"""Zhipu's OpenAI-compatible chat API, including GLM reasoning metadata."""

import os
from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatResult
from langchain_openai import ChatOpenAI

from .config import load_environment


class ZhipuChatModel(ChatOpenAI):
    """Retain reasoning_content across non-streaming GLM tool-call turns."""

    def _create_chat_result(self, response: Any, generation_info: dict | None = None) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        payload = response if isinstance(response, dict) else response.model_dump()
        for choice, generation in zip(payload["choices"], result.generations, strict=True):
            reasoning = choice["message"].get("reasoning_content")
            if reasoning is not None and isinstance(generation.message, AIMessage):
                generation.message.additional_kwargs["reasoning_content"] = reasoning
        return result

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


def create_model() -> ZhipuChatModel:
    """Use independent ZHIPU settings; existing environment variables override .env."""
    load_environment()
    api_key = os.getenv("ZHIPU_API_KEY", "").strip()
    if not api_key or api_key == "your-zhipu-api-key":
        raise ValueError("Set ZHIPU_API_KEY in your .env file or environment first.")
    thinking = (os.getenv("ZHIPU_THINKING") or "disabled").strip().lower()
    if thinking not in {"enabled", "disabled"}:
        raise ValueError("ZHIPU_THINKING must be 'enabled' or 'disabled'.")
    return ZhipuChatModel(
        model=os.getenv("ZHIPU_MODEL", "").strip() or "glm-4.7-flash",
        api_key=api_key,
        base_url=os.getenv("ZHIPU_BASE_URL", "").strip() or "https://open.bigmodel.cn/api/paas/v4/",
        extra_body={"thinking": {"type": thinking}},
        timeout=120,
        max_retries=2,
        use_responses_api=False,
    )
