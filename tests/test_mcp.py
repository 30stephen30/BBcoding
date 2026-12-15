"""Tests for Phase 3: MCP config validation, approval gates, and offline stdio E2E server."""

from __future__ import annotations

import json
import sys
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import ToolException

from mokioclaw.agents import code_agent
from mokioclaw.core.approval import ApprovalDecision
from mokioclaw.mcp import (
    MCPConfig,
    MCPToolManager,
    load_mcp_config,
    resolve_mcp_config_path,
)
from mokioclaw.mcp.client import (
    check_mcp_approval,
    make_namespaced_tool_name,
    schema_to_pydantic_model,
)

_DUMMY_STDIO_SERVER = '''
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("demo")


@mcp.tool()
def add_numbers(a: int, b: int) -> str:
    """Add two integers and return their sum."""
    return str(a + b)


@mcp.tool()
def echo_tag(text: str, prefix: str = "tag") -> str:
    """Echo text with a prefix."""
    return f"{prefix}:{text}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
'''


def test_mcp_config_validation_and_env_expansion(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_MCP_TOKEN", "secret-token-xyz")
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "docs_http": {
                        "transport": "streamable_http",
                        "url": "https://example.com/mcp",
                        "headers": {"Authorization": "Bearer ${DEMO_MCP_TOKEN}"},
                        "read_only": True,
                    },
                    "local_cli": {
                        "transport": "stdio",
                        "command": sys.executable,
                        "args": ["-c", "print(1)"],
                        "env": {"API_KEY": "${DEMO_MCP_TOKEN}"},
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    config = load_mcp_config(cfg_path)
    assert set(config.mcpServers) == {"docs_http", "local_cli"}
    assert config.mcpServers["docs_http"].resolved_headers()["Authorization"] == (
        "Bearer secret-token-xyz"
    )
    assert config.mcpServers["local_cli"].resolved_env()["API_KEY"] == "secret-token-xyz"
    # Raw config file still preserves placeholder, never expanded on disk.
    assert "secret-token-xyz" not in cfg_path.read_text(encoding="utf-8")


def test_mcp_config_rejects_invalid_server_names_and_transports():
    with pytest.raises(ValueError):
        MCPConfig.model_validate({"mcpServers": {"bad name!": {"command": "python"}}})
    with pytest.raises(ValueError):
        MCPConfig.model_validate({"mcpServers": {"s1": {"transport": "stdio"}}})
    with pytest.raises(ValueError):
        MCPConfig.model_validate(
            {"mcpServers": {"s1": {"transport": "streamable_http", "url": "ftp://bad"}}}
        )


def test_resolve_mcp_config_path_priority(state, tmp_path, monkeypatch):
    assert resolve_mcp_config_path(state) is None

    ws_cfg = state.workspace / ".mokioclaw" / "mcp.json"
    ws_cfg.parent.mkdir(parents=True, exist_ok=True)
    ws_cfg.write_text('{"mcpServers": {}}', encoding="utf-8")
    assert resolve_mcp_config_path(state) == ws_cfg

    env_cfg = tmp_path / "env_mcp.json"
    env_cfg.write_text('{"mcpServers": {}}', encoding="utf-8")
    monkeypatch.setenv("MOKIOCLAW_MCP_CONFIG", str(env_cfg))
    assert resolve_mcp_config_path(state) == env_cfg

    explicit_cfg = tmp_path / "explicit.json"
    explicit_cfg.write_text('{"mcpServers": {}}', encoding="utf-8")
    state_explicit = replace(state, mcp_config=explicit_cfg)
    assert resolve_mcp_config_path(state_explicit) == explicit_cfg

    with pytest.raises(FileNotFoundError):
        resolve_mcp_config_path(replace(state, mcp_config=tmp_path / "missing.json"))


def test_mcp_approval_policy_and_schema_generation():
    assert make_namespaced_tool_name("my-server", "read.file") == "mcp__my-server__read_file"
    model = schema_to_pydantic_model(
        "SampleArgs",
        {
            "type": "object",
            "properties": {
                "a": {"type": "integer", "description": "first"},
                "b": {"type": "string", "default": "ok"},
            },
            "required": ["a"],
        },
    )
    inst = model(a=3)
    assert inst.a == 3 and inst.b == "ok"

    # read_only bypasses approval even in deny mode
    assert (
        check_mcp_approval(
            server_name="docs",
            tool_name="search",
            namespaced_name="mcp__docs__search",
            arguments={"q": "hi"},
            read_only=True,
            approval_mode="deny",
            approval_handler=None,
        )
        is None
    )
    # Non-read-only denied in deny mode
    denied = check_mcp_approval(
        server_name="ops",
        tool_name="deploy",
        namespaced_name="mcp__ops__deploy",
        arguments={"env": "prod"},
        read_only=False,
        approval_mode="deny",
        approval_handler=None,
    )
    assert denied is not None and denied["ok"] is False and denied["requires_approval"] is True

    # Non-read-only inline handler approves
    seen = []

    def approve(req):
        seen.append(req)
        return ApprovalDecision(True, "ok")

    assert (
        check_mcp_approval(
            server_name="ops",
            tool_name="deploy",
            namespaced_name="mcp__ops__deploy",
            arguments={"env": "staging"},
            read_only=False,
            approval_mode="inline",
            approval_handler=approve,
        )
        is None
    )
    assert len(seen) == 1 and seen[0].tool_name == "mcp__ops__deploy"


def test_mcp_stdio_e2e_discovery_invocation_approval_and_code_agent(state, tmp_path, monkeypatch):
    server_script = tmp_path / "demo_mcp_server.py"
    server_script.write_text(_DUMMY_STDIO_SERVER, encoding="utf-8")

    # 1. Read-only server allows direct invocation even with approval_mode="deny"
    cfg_ro = MCPConfig.model_validate(
        {
            "mcpServers": {
                "demo": {
                    "transport": "stdio",
                    "command": sys.executable,
                    "args": [str(server_script)],
                    "read_only": True,
                    "allowed_tools": ["add_numbers", "echo_tag"],
                }
            }
        }
    )
    with MCPToolManager(cfg_ro, approval_mode="deny") as manager:
        names = {tool.name for tool in manager.tools}
        assert names == {"mcp__demo__add_numbers", "mcp__demo__echo_tag"}
        add_tool = next(t for t in manager.tools if t.name == "mcp__demo__add_numbers")
        assert add_tool.invoke({"a": 19, "b": 23}) == "42"

        # Verify codeAgent can execute an MCP tool seamlessly end-to-end.
        responses = iter(
            [
                AIMessage(
                    content="Calling MCP add_numbers",
                    tool_calls=[
                        {
                            "name": "mcp__demo__add_numbers",
                            "args": {"a": 7, "b": 8},
                            "id": "mcp-call-1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="The MCP sum is 15."),
            ]
        )

        class FakeModel:
            def __init__(self):
                self.histories = []

            def bind_tools(self, tools):
                return self

            def invoke(self, messages):
                self.histories.append(list(messages))
                return next(responses)

        fake = FakeModel()
        monkeypatch.setattr(code_agent, "create_model", lambda: fake)
        result = code_agent.run_code_agent(
            {"task": "Sum 7+8", "runtime": state, "todos": [], "mcp_tools": manager.tools},
            "Use MCP add_numbers",
        )
        assert result["ok"] is True
        assert "15" in result["summary"]
        assert fake.histories[1][-1].content == "15"

    # 2. Non-read-only server is blocked under approval_mode="deny"
    cfg_rw = MCPConfig.model_validate(
        {
            "mcpServers": {
                "demo_rw": {
                    "transport": "stdio",
                    "command": sys.executable,
                    "args": [str(server_script)],
                    "read_only": False,
                }
            }
        }
    )
    with MCPToolManager(cfg_rw, approval_mode="deny") as manager_rw:
        echo_tool = next(t for t in manager_rw.tools if t.name == "mcp__demo_rw__echo_tag")
        denied_payload = json.loads(echo_tool.invoke({"text": "hello"}))
        assert denied_payload["ok"] is False
        assert denied_payload["requires_approval"] is True
        assert denied_payload["approved"] is False


def test_mcp_disconnected_tool_raises_tool_exception():
    mgr = MCPToolManager(MCPConfig())
    with pytest.raises(ToolException, match="not connected"):
        mgr._invoke_remote("missing", "ping", 5.0, {})
