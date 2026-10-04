import importlib
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from typer.testing import CliRunner

from mokioclaw.core import RuntimeState

cli = importlib.import_module("mokioclaw.cli.app")
provider = importlib.import_module("mokioclaw.providers.openai_provider")
config = importlib.import_module("mokioclaw.providers.config")
runner = CliRunner()


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.histories = []

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def invoke(self, messages):
        self.histories.append(list(messages))
        return next(self.responses)


def test_cli_help_needs_no_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    assert "--workspace" in result.output


@pytest.mark.parametrize("explicit_workspace", [True, False])
def test_cli_creates_workspace_and_completes_real_tool_cycle(
    tmp_path,
    monkeypatch,
    explicit_workspace,
):
    monkeypatch.chdir(tmp_path)
    model = FakeModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "FileWriteTool",
                        "args": {"file_path": "hello.txt", "content": "hello"},
                        "id": "call-1",
                        "type": "tool_call",
                    },
                    {
                        "name": "FileReadTool",
                        "args": {"file_path": "hello.txt"},
                        "id": "call-2",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content="完成了"),
        ]
    )
    monkeypatch.setattr(cli, "create_model", lambda: model)
    args = ["创建 hello.txt"]
    workspace = tmp_path / ("custom" if explicit_workspace else "workspace")
    if explicit_workspace:
        args.extend(["--workspace", str(workspace)])
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert "完成了" in result.output
    assert (workspace / "hello.txt").read_text() == "hello"
    results = [m for m in model.histories[1] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == ["call-1", "call-2"]
    assert results[1].content == "hello"


def test_unknown_tool_is_reported_to_model(state, monkeypatch):
    model = FakeModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "UnknownTool",
                        "args": {},
                        "id": "unknown",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="recovered"),
        ]
    )
    monkeypatch.setattr(cli, "create_model", lambda: model)
    assert cli.run_task("task", state) == "recovered"
    message = model.histories[1][-1]
    assert message.status == "error"
    assert message.tool_call_id == "unknown"


def test_cli_missing_key_has_clean_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(config, "find_dotenv", lambda **kwargs: "")
    result = runner.invoke(cli.app, ["task"])
    assert result.exit_code == 1
    assert "DEEPSEEK_API_KEY" in result.output
    assert "Traceback" not in result.output


def test_cli_rejects_empty_task():
    result = runner.invoke(cli.app, [" "])
    assert result.exit_code == 2


def test_step_limit_is_enforced(state, monkeypatch):
    model = FakeModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "GrepTool",
                        "args": {"pattern": "x"},
                        "id": "loop",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    monkeypatch.setattr(cli, "create_model", lambda: model)
    with pytest.raises(RuntimeError, match="within 1 model steps"):
        cli.run_task("task", state, max_steps=1)


def test_provider_dotenv_and_environment_precedence(tmp_path, monkeypatch):
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "OPENAI_API_KEY=test-dotenv-key\nOPENAI_MODEL=test-model\n"
        "OPENAI_BASE_URL=https://example.com/v1\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    # Record/restores dotenv side effects via monkeypatch's environment stack.
    for name in ["OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL"]:
        monkeypatch.setenv(name, "temporary")
        monkeypatch.delenv(name)
    captured = {}
    monkeypatch.setattr(
        provider, "ChatOpenAI", lambda **kwargs: captured.update(kwargs) or captured
    )
    assert provider.create_model()["api_key"] == "test-dotenv-key"
    assert captured["model"] == "test-model"
    assert captured["base_url"] == "https://example.com/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "test-environment-key")
    assert provider.create_model()["api_key"] == "test-environment-key"


def test_default_model_configuration(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "find_dotenv", lambda **kwargs: "")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(provider, "ChatOpenAI", lambda **kwargs: kwargs)
    model = provider.create_model()
    assert model["model"] == "gpt-4o-mini"
    assert model["timeout"] == 60


def test_runtime_state_rejects_file_as_workspace(tmp_path):
    path = tmp_path / "file.txt"
    path.write_text("file")
    with pytest.raises((ValueError, FileExistsError)):
        RuntimeState(Path(path))
