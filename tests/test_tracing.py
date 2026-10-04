import importlib

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from typer.testing import CliRunner

from mokioclaw.cli.tracing import ConsoleTrace
from mokioclaw.tools.file_tools import FileWriteTool

cli = importlib.import_module("mokioclaw.cli.app")


class Model:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.histories = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.histories.append(list(messages))
        return next(self.responses)


def action(name, arguments, call_id="trace-call"):
    return AIMessage(
        content="我将执行这个操作。",
        tool_calls=[
            {
                "name": name,
                "args": arguments,
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


def test_default_cli_trace_shows_arguments_results_and_next_context(state, monkeypatch):
    model = Model(
        [
            action("FileWriteTool", {"file_path": "hello.txt", "content": "你好"}),
            AIMessage(content="任务完成"),
        ]
    )
    monkeypatch.setattr(cli, "create_model", lambda: model)
    result = CliRunner().invoke(cli.app, ["写入文件", "--workspace", str(state.workspace)])
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "任务完成"
    log = result.stderr
    assert "[轮 1/20] Decision" in log
    assert '"file_path": "hello.txt"' in log
    assert '"content": "你好"' in log
    assert '"result": "Wrote 6 bytes to hello.txt"' in log
    assert '"tool_call_id": "trace-call"' in log
    assert '"type": "ToolMessage"' in log
    assert '"message_count": 4' in log
    assert log.index("Action 1/1") < log.index("[轮 1] Observation") < log.index("[轮 1] Context")
    assert log.index("Continue") < log.index("[轮 2/20]") < log.index("[Final]")
    assert model.histories[1][-1].tool_call_id == "trace-call"


def test_no_trace_cli_preserves_behavior_and_stdout(state, monkeypatch):
    model = Model(
        [
            action("FileWriteTool", {"file_path": "quiet.txt", "content": "quiet"}),
            AIMessage(content="完成"),
        ]
    )
    monkeypatch.setattr(cli, "create_model", lambda: model)
    result = CliRunner().invoke(
        cli.app,
        ["task", "--workspace", str(state.workspace), "--no-trace"],
    )
    assert result.exit_code == 0
    assert result.stdout.strip() == "完成"
    assert result.stderr == ""
    assert (state.workspace / "quiet.txt").read_text() == "quiet"


def test_action_is_visible_before_tool_runs(state, monkeypatch, capsys):
    def inspect_log(value: str) -> str:
        """Inspect what was printed before entering the actual tool function."""
        log = capsys.readouterr().err
        assert "Decision" in log
        assert "Action 1/1" in log
        assert '"value": "hello"' in log
        return "observed"

    tool = StructuredTool.from_function(inspect_log, name="InspectLog")
    model = Model([action("InspectLog", {"value": "hello"}), AIMessage(content="done")])
    monkeypatch.setattr(cli, "create_model", lambda: model)
    monkeypatch.setattr(cli, "build_tools", lambda state: [tool])
    assert cli.run_task("task", state) == "done"
    assert '"result": "observed"' in capsys.readouterr().err


@pytest.mark.parametrize("limit", [120, 0])
def test_truncation_only_affects_display_not_model_context(state, monkeypatch, capsys, limit):
    content = "START-" + "内容" * 3000 + "-END"
    FileWriteTool(state).run("long.txt", content)
    model = Model([action("FileReadTool", {"file_path": "long.txt"}), AIMessage(content="done")])
    monkeypatch.setattr(cli, "create_model", lambda: model)
    assert cli.run_task("task", state, trace_limit=limit) == "done"
    log = capsys.readouterr().err
    assert model.histories[1][-1].content == content
    if limit:
        assert "显示已截断" in log
        assert "-END" not in log
    else:
        assert "显示已截断" not in log
        assert content in log


def test_display_redacts_keys_without_changing_execution(state, monkeypatch, capsys):
    secret = "test-real-secret-key-for-trace"
    monkeypatch.setenv("DEEPSEEK_API_KEY", secret)
    response = action("FileWriteTool", {"file_path": "key.txt", "content": secret})
    response.additional_kwargs["reasoning_content"] = "hidden-model-reasoning"
    model = Model([response, AIMessage(content="done")])
    monkeypatch.setattr(cli, "create_model", lambda: model)
    assert cli.run_task("task", state) == "done"
    log = capsys.readouterr().err
    assert secret not in log
    assert "[REDACTED]" in log
    assert "hidden-model-reasoning" not in log
    assert (state.workspace / "key.txt").read_text() == secret
    assert model.histories[1][-2].additional_kwargs["reasoning_content"] == "hidden-model-reasoning"


def test_nested_secret_fields_are_redacted(capsys):
    ConsoleTrace().emit("event", {"arguments": {"password": "private", "count": 2}})
    log = capsys.readouterr().err
    assert "private" not in log
    assert '"password": "[REDACTED]"' in log
    assert '"count": 2' in log


@pytest.mark.parametrize(
    "call",
    [
        action("UnknownTool", {}),
        action("FileReadTool", {"file_path": "../outside.txt"}),
        action("FileReadTool", {}),
    ],
)
def test_tool_errors_are_visible_and_sent_back_for_recovery(state, monkeypatch, capsys, call):
    model = Model([call, AIMessage(content="recovered")])
    monkeypatch.setattr(cli, "create_model", lambda: model)
    assert cli.run_task("task", state) == "recovered"
    log = capsys.readouterr().err
    assert '"tool_status": "error"' in log
    assert "Observation" in log
    assert model.histories[1][-1].status == "error"


@pytest.mark.parametrize(
    "exit_code,timed_out,expected",
    [
        (0, False, "success"),
        (7, False, "failed"),
        (-1, True, "timed_out"),
    ],
)
def test_bash_command_status_is_distinct_from_tool_status(
    state,
    monkeypatch,
    capsys,
    exit_code,
    timed_out,
    expected,
):
    def execute(command: str) -> dict:
        """Return a subprocess-style result without launching a process."""
        return {
            "shell": "powershell",
            "stdout": "out",
            "stderr": "err",
            "exit_code": exit_code,
            "timed_out": timed_out,
        }

    tool = StructuredTool.from_function(execute, name="BashTool")
    model = Model([action("BashTool", {"command": "test"}), AIMessage(content="done")])
    monkeypatch.setattr(cli, "build_tools", lambda state: [tool])
    monkeypatch.setattr(cli, "create_model", lambda: model)
    assert cli.run_task("task", state) == "done"
    log = capsys.readouterr().err
    assert '"tool_status": "success"' in log
    assert f'"command_status": "{expected}"' in log
    assert f'"exit_code": {exit_code}' in log
    assert '"stdout": "out"' in log


def test_multiple_actions_in_one_turn_are_logged_in_order(state, monkeypatch, capsys):
    write = action("FileWriteTool", {"file_path": "a.txt", "content": "a"}, "write-id")
    read = action("FileReadTool", {"file_path": "a.txt"}, "read-id")
    response = AIMessage(content="", tool_calls=write.tool_calls + read.tool_calls)
    model = Model([response, AIMessage(content="done")])
    monkeypatch.setattr(cli, "create_model", lambda: model)
    assert cli.run_task("task", state) == "done"
    log = capsys.readouterr().err
    assert log.index("Action 1/2") < log.index("Action 2/2")
    assert '"tool_calls_processed": 2' in log
    assert [m.tool_call_id for m in model.histories[1][-2:]] == ["write-id", "read-id"]


def test_model_failure_and_step_limit_show_stop_reasons(state, monkeypatch, capsys):
    class FailingModel(Model):
        def invoke(self, messages):
            raise RuntimeError("test-model-error")

    monkeypatch.setattr(cli, "create_model", lambda: FailingModel([]))
    with pytest.raises(RuntimeError, match="test-model-error"):
        cli.run_task("task", state)
    assert "模型调用失败，循环停止" in capsys.readouterr().err
    model = Model([action("GrepTool", {"pattern": "hello"})])
    monkeypatch.setattr(cli, "create_model", lambda: model)
    with pytest.raises(RuntimeError, match="within 1 model steps"):
        cli.run_task("task", state, max_steps=1)
    log = capsys.readouterr().err
    assert "[Stop]" in log
    assert "[Final]" not in log
    assert "Continue" not in log


def test_invalid_tool_request_is_logged_without_execution(state, monkeypatch, capsys):
    model = Model(
        [
            AIMessage(
                content="",
                invalid_tool_calls=[
                    {
                        "name": "FileWriteTool",
                        "args": "{",
                        "id": "invalid-id",
                        "error": "invalid JSON",
                    }
                ],
            )
        ]
    )
    monkeypatch.setattr(cli, "create_model", lambda: model)
    with pytest.raises(RuntimeError, match="invalid tool-call arguments"):
        cli.run_task("task", state)
    log = capsys.readouterr().err
    assert '"invalid_tool_calls"' in log
    assert "工具请求参数无效" in log
    assert "Action" not in log.split("[轮 1/20]", 1)[1]
    assert not list(state.workspace.iterdir())
