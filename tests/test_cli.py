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
    assert "--max-attempts" in result.output
    assert "--log-file" in result.output


def test_cli_passes_context_budget(tmp_path, monkeypatch):
    captured = {}

    def run_task(task, state, **kwargs):
        captured.update(kwargs)
        return "Done"

    monkeypatch.setattr(cli, "run_task", run_task)
    result = runner.invoke(
        cli.app,
        [
            "Task",
            "--workspace",
            str(tmp_path / "workspace"),
            "--context-token-limit",
            "128000",
            "--no-trace",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["context_token_limit"] == 128000


@pytest.mark.parametrize("explicit_workspace", [True, False])
def test_cli_creates_workspace_and_completes_real_tool_cycle(
    tmp_path,
    monkeypatch,
    explicit_workspace,
    mock_workflow,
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
    mock_workflow(model)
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


def test_unknown_tool_is_reported_to_model(state, mock_workflow):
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
    mock_workflow(model)
    assert "recovered" in cli.run_task("task", state)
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


def test_step_limit_is_enforced(state, mock_workflow):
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
    mock_workflow(model, passed=False)
    answer = cli.run_task("task", state, max_steps=1, max_attempts=1)
    assert "Status: FAILED" in answer
    assert "within 1 model steps" in answer
    assert len(model.histories) == 1


@pytest.mark.parametrize("max_attempts", [1, 4])
def test_cli_forwards_attempt_limit(tmp_path, monkeypatch, max_attempts):
    captured = {}

    def run(task, state, **kwargs):
        captured.update(kwargs)
        return "finished"

    monkeypatch.setattr(cli, "run_task", run)
    result = runner.invoke(
        cli.app, ["task", "--workspace", str(tmp_path), "--max-attempts", str(max_attempts)]
    )
    assert result.exit_code == 0
    assert captured["max_attempts"] == max_attempts


def test_cli_default_attempt_limit(tmp_path, monkeypatch):
    captured = {}

    def run(task, state, **kwargs):
        captured.update(kwargs)
        return "finished"

    monkeypatch.setattr(cli, "run_task", run)
    result = runner.invoke(cli.app, ["task", "--workspace", str(tmp_path)])
    assert result.exit_code == 0
    assert captured["max_attempts"] == 3


@pytest.mark.parametrize("flag", ["--max-attempts", "--max-steps"])
def test_cli_rejects_invalid_limits(flag):
    result = runner.invoke(cli.app, ["task", flag, "0"])
    assert result.exit_code == 2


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
