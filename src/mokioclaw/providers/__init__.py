import os

from langchain_core.language_models.chat_models import BaseChatModel

from . import deepseek_provider, openai_provider
from .config import load_environment


def create_model() -> BaseChatModel:
    """Select the provider from .env; DeepSeek is the default."""
    load_environment()
    provider = (os.getenv("MOKIOCLAW_PROVIDER") or "deepseek").strip().lower()
    if provider == "deepseek":
        return deepseek_provider.create_model()
    if provider == "openai":
        return openai_provider.create_model()
    raise ValueError("MOKIOCLAW_PROVIDER must be 'deepseek' or 'openai'.")


__all__ = ["create_model"]
