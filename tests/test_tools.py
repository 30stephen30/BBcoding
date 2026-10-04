import os
import subprocess
import time
from pathlib import Path

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool, ToolException

from mokioclaw.core.paths import resolve_workspace_path
from mokioclaw.tools.bash_tool import BashTool, _shell_command
from mokioclaw.tools.file_tools import FileEditTool, FileReadTool, FileWriteTool
from mokioclaw.tools.grep_tool import GrepTool
from mokioclaw.tools.registry import build_tools


def test_state_creates_and_resolves_workspace(state):
    assert state.workspace.is_absolute()
    assert state.workspace.is_dir()


def test_write_read_and_preserve_newlines(state):
    FileWriteTool(state).run("nested/sample.txt", "第一行\r\nsecond\r\nthird\n")
    assert FileReadTool(state).run("nested/sample.txt", offset=1, limit=1) == "second\r\n"
    assert FileReadTool(state).run("nested/sample.txt", offset=9) == ""
    FileWriteTool(state).run("nested/sample.txt", "overwritten")
    assert FileReadTool(state).run("nested/sample.txt") == "overwritten"


@pytest.mark.parametrize("offset,limit", [(-1, 1), (0, 0), (0, -1)])
def test_read_rejects_invalid_ranges(state, offset, limit):
    FileWriteTool(state).run("sample.txt", "hello")
    with pytest.raises(ToolException):
        FileReadTool(state).run("sample.txt", offset, limit)


def test_edit_unique_text_and_keep_crlf(state):
    FileWriteTool(state).run("sample.txt", "hello\r\nworld\r\n")
    FileEditTool(state).run("sample.txt", "world", "世界")
    assert (state.workspace / "sample.txt").read_bytes() == "hello\r\n世界\r\n".encode()


@pytest.mark.parametrize(
    "content,old_text",
    [
        ("one one", "one"),
        ("aaa", "aa"),
        ("hello", "absent"),
        ("hello", ""),
    ],
)
def test_edit_ambiguity_or_missing_match_does_not_change_file(state, content, old_text):
    FileWriteTool(state).run("sample.txt", content)
    with pytest.raises(ToolException):
        FileEditTool(state).run("sample.txt", old_text, "replacement")
    assert FileReadTool(state).run("sample.txt") == content


@pytest.mark.parametrize(
    "tool,arguments",
    [
        (FileReadTool, {}),
        (FileWriteTool, {"content": "changed"}),
        (FileEditTool, {"old_text": "secret", "new_text": "changed"}),
    ],
)
@pytest.mark.parametrize("absolute", [False, True])
def test_file_tools_block_escape(state, tool, arguments, absolute):
    outside = state.workspace.parent / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    path = str(outside) if absolute else "../outside.txt"
    with pytest.raises(ToolException, match="outside workspace"):
        tool(state).run(path, **arguments)
    assert outside.read_text() == "secret"


def test_path_check_uses_boundary_not_string_prefix(state):
    sibling = state.workspace.parent / "workspace-other" / "file.txt"
    with pytest.raises(ToolException, match="outside workspace"):
        resolve_workspace_path(state, sibling)


def test_file_tools_block_symlink_escape(state):
    outside = state.workspace.parent / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    link = state.workspace / "link.txt"
    try:
        link.symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"OS does not permit symbolic links: {exc}")
    for tool, arguments in [
        (FileReadTool, {}),
        (FileWriteTool, {"content": "changed"}),
        (FileEditTool, {"old_text": "secret", "new_text": "changed"}),
    ]:
        with pytest.raises(ToolException, match="outside workspace"):
            tool(state).run("link.txt", **arguments)
    assert GrepTool(state).run("secret") == "No matches found."
    assert outside.read_text() == "secret"


def test_hard_links_are_rejected(state):
    outside = state.workspace.parent / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    try:
        os.link(outside, state.workspace / "link.txt")
    except OSError as exc:
        pytest.skip(f"OS does not permit hard links: {exc}")
    with pytest.raises(ToolException, match="Hard-linked"):
        FileWriteTool(state).run("link.txt", "changed")
    assert outside.read_text() == "secret"


def test_grep_regex_recursive_glob_and_case(state):
    write = FileWriteTool(state)
    write.run("a.py", "TODO: root\nignore\n")
    write.run("nested/b.py", "todo: nested\nTODO: second\n")
    write.run("nested/c.txt", "TODO: filtered\n")
    for pattern in ["*.py", "**/*.py"]:
        assert GrepTool(state).run(r"^todo:", glob=pattern, ignore_case=True).splitlines() == [
            "a.py:1:TODO: root",
            "nested/b.py:1:todo: nested",
            "nested/b.py:2:TODO: second",
        ]
    assert GrepTool(state).run("TODO", path="nested/b.py") == "nested/b.py:2:TODO: second"


def test_grep_head_limit_and_binary_files(state):
    FileWriteTool(state).run("a.txt", "match\nmatch\n")
    (state.workspace / "binary.bin").write_bytes(b"\x00match")
    (state.workspace / "nonutf8.bin").write_bytes(b"\xffmatch")
    assert GrepTool(state).run("match", head_limit=1) == ("a.txt:1:match\n[results truncated]")
    assert GrepTool(state).run("match", head_limit=2) == "a.txt:1:match\na.txt:2:match"


@pytest.mark.parametrize(
    "arguments",
    [
        {"pattern": "["},
        {"pattern": "hello", "head_limit": 0},
        {"pattern": "hello", "path": "../"},
        {"pattern": "hello", "path": "missing"},
    ],
)
def test_grep_invalid_inputs(state, arguments):
    with pytest.raises(ToolException):
        GrepTool(state).run(**arguments)


def test_registry_schema_and_real_tool_call(state):
    tools = build_tools(state)
    assert len(tools) == 5
    assert all(isinstance(tool, StructuredTool) for tool in tools)
    assert {tool.name for tool in tools} == {
        "FileReadTool",
        "FileWriteTool",
        "FileEditTool",
        "GrepTool",
        "BashTool",
    }
    for tool in tools:
        assert "state" not in tool.args
    result = tools[1].invoke(
        {
            "name": "FileWriteTool",
            "args": {"file_path": "hello.txt", "content": "hi"},
            "id": "write-1",
            "type": "tool_call",
        }
    )
    assert isinstance(result, ToolMessage)
    assert result.tool_call_id == "write-1"
    assert result.status == "success"
    assert FileReadTool(state).run("hello.txt") == "hi"
    blocked = tools[0].invoke(
        {
            "name": "FileReadTool",
            "args": {"file_path": "../outside.txt"},
            "id": "read-1",
            "type": "tool_call",
        }
    )
    assert blocked.status == "error"
    assert "outside workspace" in blocked.content


def test_bash_workspace_stdout_stderr_and_exit_code(state):
    shell, _ = _shell_command("unused")
    command = (
        "pwd; printf 'problem' >&2; exit 7"
        if shell == "bash"
        else "(Get-Location).Path; [Console]::Error.Write('problem'); exit 7"
    )
    result = BashTool(state).run(command)
    assert result["shell"] == shell
    assert result["exit_code"] == 7
    assert result["timed_out"] is False
    assert "problem" in result["stderr"]
    if shell == "powershell":
        assert Path(result["stdout"].strip()) == state.workspace
    else:
        assert "workspace" in result["stdout"]


def test_bash_timeout_kills_children(state):
    shell, _ = _shell_command("unused")
    command = (
        "(sleep 2; printf 'escaped' > escaped.txt) & wait"
        if shell == "bash"
        else 'powershell -NoProfile -Command "Start-Sleep -Seconds 2; '
        'Set-Content escaped.txt escaped"'
    )
    started = time.monotonic()
    result = BashTool(state).run(command, timeout_seconds=0.5)
    assert result["timed_out"] is True
    assert result["exit_code"] != 0
    assert time.monotonic() - started < 5
    time.sleep(2.2)
    assert not (state.workspace / "escaped.txt").exists()


@pytest.mark.parametrize(
    "command,timeout",
    [
        (" ", 1),
        ("echo hi", 0),
        ("echo hi", -1),
        ("echo hi", float("inf")),
        ("echo hi", float("nan")),
    ],
)
def test_bash_invalid_inputs(state, command, timeout):
    with pytest.raises(ToolException):
        BashTool(state).run(command, timeout)


def test_bash_start_failure_is_tool_error(state, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("cannot start")

    monkeypatch.setattr(subprocess, "Popen", fail)
    with pytest.raises(ToolException, match="Cannot execute command"):
        BashTool(state).run("echo hello")
