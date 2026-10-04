import pytest

from mokioclaw.core import RuntimeState


@pytest.fixture(autouse=True)
def isolated_provider_environment(monkeypatch):
    # Do not use real credentials, and restore dotenv's direct environment writes.
    for name in [
        "MOKIOCLAW_PROVIDER",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_MODEL",
        "DEEPSEEK_BASE_URL",
        "DEEPSEEK_THINKING",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_BASE_URL",
    ]:
        monkeypatch.setenv(name, "temporary-test-value")
        monkeypatch.delenv(name)


@pytest.fixture
def state(tmp_path):
    return RuntimeState(tmp_path / "workspace")
