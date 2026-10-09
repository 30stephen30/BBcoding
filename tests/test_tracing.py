import importlib

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from typer.testing import CliRunner

from mokioclaw.agents import code_agent
from mokioclaw.cli.tracing import ConsoleTrace
from mokioclaw.graph import nodes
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


def read_log(state):
    files = (state.workspace.parent / "logs").glob("*.log")
    return max(files, key=lambda path: path.name).read_text(encoding="utf-8")


def test_default_cli_trace_shows_arguments_results_and_next_context(state, mock_workflow):
    model = Model(
        [
            action("FileWriteTool", {"file_path": "hello.txt", "content": "你好"}),
            AIMessage(content="任务完成"),
        ]
    )
    mock_workflow(model)
    result = CliRunner().invoke(cli.app, ["写入文件", "--workspace", str(state.workspace)])
    assert result.exit_code == 0, result.output
    assert "任务完成" in result.stdout
    assert "Status: PASSED" in result.stdout
    assert "日志已保存：" in result.stderr
    assert "Decision" not in result.stderr
    assert "📋 Planner" not in result.stderr
    log = read_log(state)
    assert "[轮 1/10] Decision" in log
    assert "📋 Planner" in log and "🔧 Code Agent" in log
    assert "✅ Verifier" in log and "📝 Final" in log
    assert '"file_path": "hello.txt"' in log
    assert '"content": "你好"' in log
    assert '"result": "Wrote 6 bytes to hello.txt"' in log
    assert '"tool_call_id": "trace-call"' in log
    assert '"type": "ToolMessage"' in log
    assert '"message_count": 4' in log
    code_log = log[log.index("🔧 Code Agent") :]
    assert code_log.index("Action 1/1") < code_log.index("[轮 1] Observation")
    assert code_log.index("[轮 1] Observation") < code_log.index("[轮 1] Context")
    assert code_log.index("[轮 1] Context") < code_log.index("[轮 2/10]")
    assert model.histories[1][-1].tool_call_id == "trace-call"


def test_no_trace_cli_preserves_behavior_and_stdout(state, mock_workflow):
    model = Model(
        [
            action("FileWriteTool", {"file_path": "quiet.txt", "content": "quiet"}),
            AIMessage(content="完成"),
        ]
    )
    mock_workflow(model)
    result = CliRunner().invoke(
        cli.app,
        ["task", "--workspace", str(state.workspace), "--no-trace"],
    )
    assert result.exit_code == 0
    assert "完成" in result.stdout
    assert "Status: PASSED" in result.stdout
    assert result.stderr == ""
    assert not (state.workspace.parent / "logs").exists()
    assert (state.workspace / "quiet.txt").read_text() == "quiet"


def test_action_is_streamed_before_observation(state, monkeypatch, capsys, mock_workflow):
    def inspect_log(value: str) -> str:
        """Return an observable tool result without additional model calls."""
        return "observed"

    tool = StructuredTool.from_function(inspect_log, name="InspectLog")
    model = Model([action("InspectLog", {"value": "hello"}), AIMessage(content="done")])
    mock_workflow(model)
    monkeypatch.setattr(code_agent, "build_tools", lambda state: [tool])
    assert "done" in cli.run_task("task", state)
    assert capsys.readouterr().err == ""
    log = read_log(state)
    assert '"value": "hello"' in log
    assert '"result": "observed"' in log
    code_log = log[log.index("🔧 Code Agent"):]
    assert code_log.index("Action 1/1") < code_log.index("Observation")


@pytest.mark.parametrize("limit", [120, 0])
def test_truncation_only_affects_display_not_model_context(state, mock_workflow, capsys, limit):
    content = "START-" + "内容" * 3000 + "-END"
    FileWriteTool(state).run("long.txt", content)
    model = Model([action("FileReadTool", {"file_path": "long.txt"}), AIMessage(content="done")])
    mock_workflow(model)
    assert "done" in cli.run_task("task", state, trace_limit=limit)
    assert capsys.readouterr().err == ""
    log = read_log(state)
    assert model.histories[1][-1].content == content
    if limit:
        assert "显示已截断" in log
        assert "-END" not in log
    else:
        assert "显示已截断" not in log
        assert content in log


def test_display_redacts_keys_without_changing_execution(state, monkeypatch, capsys, mock_workflow):
    secret = "test-real-secret-key-for-trace"
    monkeypatch.setenv("DEEPSEEK_API_KEY", secret)
    response = action("FileWriteTool", {"file_path": "key.txt", "content": secret})
    response.additional_kwargs["reasoning_content"] = "hidden-model-reasoning"
    model = Model([response, AIMessage(content="done")])
    mock_workflow(model)
    assert "done" in cli.run_task("task", state)
    assert capsys.readouterr().err == ""
    log = read_log(state)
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
def test_tool_errors_are_visible_and_sent_back_for_recovery(state, mock_workflow, capsys, call):
    model = Model([call, AIMessage(content="recovered")])
    mock_workflow(model)
    assert "recovered" in cli.run_task("task", state)
    assert capsys.readouterr().err == ""
    log = read_log(state)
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
    mock_workflow,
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
    monkeypatch.setattr(code_agent, "build_tools", lambda state: [tool])
    mock_workflow(model)
    assert "done" in cli.run_task("task", state)
    assert capsys.readouterr().err == ""
    log = read_log(state)
    assert '"tool_status": "success"' in log
    assert f'"command_status": "{expected}"' in log
    assert f'"exit_code": {exit_code}' in log
    assert '"stdout": "out"' in log


def test_multiple_actions_in_one_turn_are_logged_in_order(state, mock_workflow, capsys):
    write = action("FileWriteTool", {"file_path": "a.txt", "content": "a"}, "write-id")
    read = action("FileReadTool", {"file_path": "a.txt"}, "read-id")
    response = AIMessage(content="", tool_calls=write.tool_calls + read.tool_calls)
    model = Model([response, AIMessage(content="done")])
    mock_workflow(model)
    assert "done" in cli.run_task("task", state)
    assert capsys.readouterr().err == ""
    log = read_log(state)
    assert log.index("Action 1/2") < log.index("Action 2/2")
    assert '"tool_calls_processed": 4' in log
    assert [m.tool_call_id for m in model.histories[1][-2:]] == ["write-id", "read-id"]


def test_model_failure_and_step_limit_show_stop_reasons(state, mock_workflow, capsys, monkeypatch):
    class FailingModel(Model):
        def invoke(self, messages):
            raise RuntimeError("test-model-error")

    monkeypatch.setattr(nodes, "create_model", lambda: FailingModel([]))
    with pytest.raises(RuntimeError, match="test-model-error"):
        cli.run_task("task", state)
    assert capsys.readouterr().err == ""
    assert "图执行失败" in read_log(state)
    model = Model([action("GrepTool", {"pattern": "hello"})])
    mock_workflow(model, passed=False)
    assert "Status: FAILED" in cli.run_task("task", state, max_steps=1, max_attempts=1)
    assert capsys.readouterr().err == ""
    log = read_log(state)
    assert "[Stop]" in log
    assert "❌ Verifier" in log
    assert "📝 Final" in log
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
    monkeypatch.setattr(nodes, "create_model", lambda: model)
    with pytest.raises(ValueError, match="invalid tool-call arguments"):
        cli.run_task("task", state)
    assert capsys.readouterr().err == ""
    log = read_log(state)
    assert '"invalid_tool_calls"' in log
    assert "工具请求参数无效" in log
    assert "Action" not in log.split("[轮 1/10]", 1)[1]
    assert not list(state.workspace.iterdir())


def test_custom_log_file_appends_and_stays_off_terminal(state, mock_workflow):
    path = state.workspace.parent / "custom" / "agent.log"
    path.parent.mkdir()
    path.write_text("Existing log\n", encoding="utf-8")
    mock_workflow(Model([AIMessage(content="完成了")]))
    result = CliRunner().invoke(
        cli.app, ["task", "--workspace", str(state.workspace), "--log-file", str(path)]
    )
    assert result.exit_code == 0
    assert result.stderr.strip() == f"日志已保存：{path}"
    assert "Decision" not in result.stdout
    assert "Status: PASSED" in result.stdout
    log = path.read_text(encoding="utf-8")
    assert log.startswith("Existing log\n")
    assert "📋 Planner" in log and "完成了" in log
    assert not (state.workspace.parent / "logs").exists()


def test_default_log_files_are_unique_and_keep_full_output(state, mock_workflow):
    content = "你好" * 5000 + "END"
    FileWriteTool(state).run("long.txt", content)
    for _ in range(2):
        model = Model(
            [action("FileReadTool", {"file_path": "long.txt"}), AIMessage(content="done")]
        )
        mock_workflow(model)
        cli.run_task("task", state)
    paths = list((state.workspace.parent / "logs").glob("*.log"))
    assert len(paths) == 2
    for path in paths:
        log = path.read_text(encoding="utf-8")
        assert content in log
        assert "显示已截断" not in log


def test_failed_run_keeps_log_and_closes_file(state, monkeypatch):
    class FailingModel(Model):
        def invoke(self, messages):
            raise RuntimeError("Provider unavailable")

    path = state.workspace.parent / "errors" / "failure.log"
    monkeypatch.setattr(nodes, "create_model", lambda: FailingModel([]))
    result = CliRunner().invoke(
        cli.app, ["task", "--workspace", str(state.workspace), "--log-file", str(path)]
    )
    assert result.exit_code == 1
    assert "日志已保存：" in result.stderr
    assert "Provider unavailable" in path.read_text(encoding="utf-8")
    assert "📋 Planner" not in result.stderr
    # Windows refuses renaming an open file, so this checks the error cleanup path.
    path.rename(path.with_name("archived.log"))


def test_file_logger_flushes_and_redacts_each_event(tmp_path, capsys):
    path = tmp_path / "events.log"
    with path.open("w", encoding="utf-8") as stream:
        observer = ConsoleTrace(stream=stream, char_limit=0)
        observer.emit("📋 Planner", {"password": "private", "text": "中文"})
        log = path.read_text(encoding="utf-8")
        assert "📋 Planner" in log and "中文" in log
        assert "private" not in log
        assert "[REDACTED]" in log
    assert capsys.readouterr().err == ""


def test_log_open_failure_does_not_start_workflow(state, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Workflow must not start if the log cannot be opened")

    monkeypatch.setattr(cli, "run_agent", fail)
    with pytest.raises(OSError):
        cli.run_task("task", state, log_file=state.workspace)
