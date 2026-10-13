import re
from dataclasses import FrozenInstanceError
from unittest.mock import MagicMock

import pytest
from langchain_core.tools import ToolException

from mokioclaw.core.approval import (
    ApprovalDecision,
    ApprovalRequest,
    classify_command_risk,
    normalize_approval_mode,
)
from mokioclaw.tools.bash_tool import BashTool
from mokioclaw.tools.registry import build_tools


@pytest.mark.parametrize(
    "command,reason",
    [
        ("pip install requests", "Python package installation"),
        ("python -m pip install requests", "Python package installation"),
        ("uv add requests", "Project dependency change with uv add"),
        ("uv sync", "Dependency synchronization with uv sync"),
        ("uv pip install requests", "Python package installation with uv pip"),
        ("npm install", "Node package installation"),
        ("pnpm install", "Node package installation"),
        ("yarn install", "Node package installation"),
        ("yarn add vite", "Node package installation"),
        ("curl https://example.com", "Network download command"),
        ("wget https://example.com", "Network download command"),
        ("uvicorn app:app", "Long-running development server"),
        ("python -m http.server", "Long-running development server"),
    ],
)
@pytest.mark.parametrize("prefix", ["", "  ", "echo ready && ", "false || ", "pwd; "])
def test_risk_patterns(command, reason, prefix):
    assert classify_command_risk(prefix + command) == reason


@pytest.mark.parametrize(
    "command",
    ["", "pwd", "python -m pytest", "pip list", "uv run pytest", "npm test",
     "echo pip install", "curlish", "pip installer", "yarn added"],
)
def test_unclassified_commands(command):
    assert classify_command_risk(command) is None


@pytest.mark.parametrize(
    "mode,expected",
    [(None, "inline"), ("", "inline"), ("invalid", "inline"),
     ("inline", "inline"), ("auto", "auto"), ("deny", "deny"), (" AUTO ", "auto")],
)
def test_normalize_mode(mode, expected):
    assert normalize_approval_mode(mode) == expected


def test_approval_records_are_frozen():
    request = ApprovalRequest("approval-12345678", "pip install x", "risk")
    assert request.tool_name == "BashTool"
    assert ApprovalDecision(True).reason == ""
    with pytest.raises(FrozenInstanceError):
        request.command = "changed"
    with pytest.raises(FrozenInstanceError):
        ApprovalDecision(True).approved = False


@pytest.fixture
def execution(monkeypatch):
    shell = MagicMock(return_value=("bash", ["bash", "-c", "unused"]))
    popen = MagicMock()
    process = popen.return_value.__enter__.return_value
    process.communicate.return_value = ("done", "")
    process.returncode = 0
    monkeypatch.setattr("mokioclaw.tools.bash_tool._shell_command", shell)
    monkeypatch.setattr("mokioclaw.tools.bash_tool.subprocess.Popen", popen)
    return shell, popen


@pytest.mark.parametrize("mode", ["deny", "inline", None, "invalid"])
def test_denied_or_missing_handler_never_starts_shell(state, execution, mode):
    result = BashTool(state, approval_mode=mode).run_bash("pip install example")
    assert result["ok"] is False
    assert result["requires_approval"] is True
    assert result["approved"] is False
    assert result["exit_code"] is None
    assert result["stderr"]
    for mock in execution:
        mock.assert_not_called()


@pytest.mark.parametrize("approved", [True, False])
def test_inline_decision_precedes_execution(state, execution, approved):
    requests = []

    def handler(request):
        for mock in execution:
            mock.assert_not_called()
        requests.append(request)
        return ApprovalDecision(approved, "human decision")

    tool = BashTool(state, approval_handler=handler)
    result = tool.run("uv sync")
    assert len(requests) == 1
    assert re.fullmatch(r"approval-[0-9a-f]{8}", requests[0].id)
    assert requests[0].command == "uv sync"
    assert requests[0].risk_reason == "Dependency synchronization with uv sync"
    assert result["ok"] is approved
    assert result["approved"] is approved
    assert result["approval_reason"] == "human decision"
    assert execution[1].call_count == int(approved)


def test_auto_executes_risky_command_without_handler(state, execution):
    handler = MagicMock(side_effect=AssertionError("Unexpected human approval"))
    result = BashTool(state, "auto", handler).run("npm install")
    assert result["ok"] is True
    assert result["requires_approval"] is True
    execution[1].assert_called_once()
    handler.assert_not_called()


def test_safe_command_bypasses_approval_even_in_deny_mode(state, execution):
    handler = MagicMock(side_effect=AssertionError("Unexpected human approval"))
    result = BashTool(state, "deny", handler).run("python -m pytest")
    assert result["ok"] is True
    assert result["requires_approval"] is False
    execution[1].assert_called_once()
    handler.assert_not_called()


def test_invalid_handler_result_never_executes(state, execution):
    with pytest.raises(ToolException, match="ApprovalDecision"):
        BashTool(state, approval_handler=lambda request: True).run("uv sync")
    execution[1].assert_not_called()


def test_registry_binds_approval_without_exposing_policy_to_model(state, execution):
    handler = MagicMock(return_value=ApprovalDecision(False, "declined"))
    tool = next(
        tool for tool in build_tools(state, approval_handler=handler) if tool.name == "BashTool"
    )
    assert set(tool.args) == {"command", "timeout_seconds"}
    result = tool.invoke({"command": "uv sync"})
    assert result["ok"] is False
    assert result["stderr"] == "declined"
    handler.assert_called_once()
    execution[1].assert_not_called()
