import os

from langchain_openai import ChatOpenAI

from .config import load_environment


def create_model() -> ChatOpenAI:
    """Load .env from cwd/parents; existing environment variables take precedence."""
    load_environment()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your-openai-api-key":
        raise ValueError("Set OPENAI_API_KEY in your .env file or environment first.")
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL") or None,
        timeout=60,
        max_retries=2,
    )
