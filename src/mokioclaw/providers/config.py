from pathlib import Path

from dotenv import find_dotenv, load_dotenv


def load_environment() -> None:
    """Load .env from cwd/parents without overriding existing environment variables."""
    dotenv_path = find_dotenv(usecwd=True)
    if dotenv_path:
        load_dotenv(Path(dotenv_path), override=False)
