"""MCP ClientSession lifecycle manager bridging external tools to LangChain StructuredTool."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import re
import threading
from collections.abc import Callable
from contextlib import AsyncExitStack
from typing import Any
from uuid import uuid4

from langchain_core.tools import StructuredTool, ToolException
from pydantic import BaseModel, ConfigDict, Field, create_model

from mokioclaw.core.approval import (
    ApprovalDecision,
    ApprovalRequest,
    normalize_approval_mode,
)
from mokioclaw.core.state import RuntimeState

from .config import MCPConfig, MCPServerConfig, load_mcp_config, resolve_mcp_config_path

_SAFE_IDENT_RE = re.compile(r"[^A-Za-z0-9_-]+")
_JSON_TYPE_MAP: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list[Any],
    "object": dict[str, Any],
}


def sanitize_tool_segment(name: str) -> str:
    cleaned = _SAFE_IDENT_RE.sub("_", name).strip("_")
    return cleaned or "tool"


def make_namespaced_tool_name(server_name: str, tool_name: str) -> str:
    return f"mcp__{sanitize_tool_segment(server_name)}__{sanitize_tool_segment(tool_name)}"


def schema_to_pydantic_model(model_name: str, input_schema: dict | None) -> type[BaseModel]:
    """Convert an MCP JSON Schema object into a Pydantic input model for StructuredTool."""
    schema = input_schema if isinstance(input_schema, dict) else {}
    properties = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = set(schema.get("required") or [])
    fields: dict[str, Any] = {}
    for prop_name, prop_def in properties.items():
        if not isinstance(prop_def, dict):
            prop_def = {}
        raw_type = prop_def.get("type")
        py_type = _JSON_TYPE_MAP.get(raw_type, Any) if isinstance(raw_type, str) else Any
        description = str(prop_def.get("description") or "")
        if prop_name in required:
            fields[prop_name] = (py_type, Field(..., description=description))
        else:
            default = prop_def.get("default", None)
            fields[prop_name] = (py_type | None, Field(default=default, description=description))
    return create_model(
        model_name,
        __config__=ConfigDict(extra="allow"),
        **fields,
    )


def format_mcp_call_result(result: Any) -> str:
    """Serialize an MCP CallToolResult into a model-readable string or raise ToolException."""
    parts: list[str] = []
    for item in getattr(result, "content", None) or []:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            parts.append(text)
            continue
        data = getattr(item, "data", None)
        if data is not None:
            mime = getattr(item, "mimeType", "application/octet-stream")
            parts.append(f"[binary content mime={mime} bytes={len(str(data))}]")
            continue
        resource = getattr(item, "resource", None)
        if resource is not None:
            parts.append(str(getattr(resource, "text", resource)))
            continue
        parts.append(str(item))
    structured = getattr(result, "structuredContent", None)
    if not parts and structured is not None:
        parts.append(json.dumps(structured, ensure_ascii=False))
    rendered = "\n".join(parts).strip() or "(empty MCP tool result)"
    if getattr(result, "isError", False):
        raise ToolException(f"MCP tool returned error: {rendered}")
    return rendered


def check_mcp_approval(
    *,
    server_name: str,
    tool_name: str,
    namespaced_name: str,
    arguments: dict[str, Any],
    read_only: bool,
    approval_mode: str | None,
    approval_handler: Callable[[ApprovalRequest], ApprovalDecision] | None,
) -> dict[str, Any] | None:
    """Enforce approval policy for non-read-only external MCP tools.

    Returns None when execution is permitted, or a denial payload dict when blocked.
    """
    if read_only:
        return None
    request = ApprovalRequest(
        id=f"approval-{uuid4().hex[:8]}",
        command=json.dumps(arguments, ensure_ascii=False, sort_keys=True),
        risk_reason=f"External MCP tool execution ({server_name}/{tool_name})",
        tool_name=namespaced_name,
        risk_level="medium",
    )
    mode = normalize_approval_mode(approval_mode)
    if mode == "auto":
        decision = ApprovalDecision(True, "Automatically approved")
    elif mode == "deny":
        decision = ApprovalDecision(False, "External MCP tools are denied by approval mode")
    elif approval_handler is None:
        decision = ApprovalDecision(False, "Inline approval requires an approval_handler")
    else:
        decision = approval_handler(request)
        if not isinstance(decision, ApprovalDecision):
            raise ToolException("approval_handler must return an ApprovalDecision")
    if decision.approved:
        return None
    return {
        "ok": False,
        "requires_approval": True,
        "approval_id": request.id,
        "risk_level": request.risk_level,
        "risk_reason": request.risk_reason,
        "approved": False,
        "approval_reason": decision.reason,
        "error": decision.reason or "MCP tool approval denied",
    }


class MCPToolManager:
    """Manage active MCP server connections on a background event loop and expose tools."""

    def __init__(
        self,
        config: MCPConfig | None = None,
        *,
        approval_mode: str | None = "inline",
        approval_handler: Callable[[ApprovalRequest], ApprovalDecision] | None = None,
    ) -> None:
        self._config = config or MCPConfig()
        self._approval_mode = approval_mode
        self._approval_handler = approval_handler
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stack: AsyncExitStack | None = None
        self._sessions: dict[str, Any] = {}
        self.tools: list[StructuredTool] = []

    @classmethod
    def from_runtime(cls, state: RuntimeState) -> MCPToolManager:
        """Create a manager from RuntimeState; returns an inert empty manager when unconfigured."""
        config_path = resolve_mcp_config_path(state)
        if config_path is None:
            return cls(
                MCPConfig(),
                approval_mode=state.approval_mode,
                approval_handler=state.approval_handler,
            )
        config = load_mcp_config(config_path)
        return cls(
            config,
            approval_mode=state.approval_mode,
            approval_handler=state.approval_handler,
        )

    @property
    def enabled_servers(self) -> dict[str, MCPServerConfig]:
        return {name: cfg for name, cfg in self._config.mcpServers.items() if cfg.enabled}

    def __enter__(self) -> MCPToolManager:
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def connect(self) -> list[StructuredTool]:
        if not self.enabled_servers:
            self.tools = []
            return self.tools
        if self._loop is not None:
            return self.tools
        ready = threading.Event()

        def _run_loop() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            ready.set()
            loop.run_forever()
            loop.close()

        self._thread = threading.Thread(target=_run_loop, name="mokioclaw-mcp", daemon=True)
        self._thread.start()
        ready.wait(timeout=5.0)
        if self._loop is None:
            raise RuntimeError("Failed to start MCP background event loop")
        try:
            future = asyncio.run_coroutine_threadsafe(self._connect_all_async(), self._loop)
            self.tools = future.result(timeout=60.0)
            return self.tools
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        loop = self._loop
        thread = self._thread
        if loop is not None and not loop.is_closed():
            if self._stack is not None:
                try:
                    fut = asyncio.run_coroutine_threadsafe(self._close_all_async(), loop)
                    fut.result(timeout=15.0)
                except Exception:
                    pass
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        self._loop = None
        self._thread = None
        self._stack = None
        self._sessions.clear()
        self.tools = []

    async def _close_all_async(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
        self._sessions.clear()

    async def _connect_all_async(self) -> list[StructuredTool]:
        try:
            import httpx
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
            from mcp.client.streamable_http import streamable_http_client
        except ImportError as exc:
            raise RuntimeError(
                "The 'mcp' package is required for MCP servers. "
                "Install it with: pip install 'mokioclaw[mcp]'"
            ) from exc

        self._stack = AsyncExitStack()
        discovered: list[StructuredTool] = []
        for server_name, cfg in self.enabled_servers.items():
            if cfg.transport == "stdio":
                env = dict(os.environ)
                env.update(cfg.resolved_env())
                params = StdioServerParameters(
                    command=cfg.command or "",
                    args=cfg.resolved_args(),
                    env=env,
                )
                read_stream, write_stream = await self._stack.enter_async_context(
                    stdio_client(params)
                )
            else:
                headers = cfg.resolved_headers()
                http_client = await self._stack.enter_async_context(
                    httpx.AsyncClient(headers=headers, timeout=cfg.timeout_seconds)
                )
                read_stream, write_stream, _ = await self._stack.enter_async_context(
                    streamable_http_client(cfg.url or "", http_client=http_client)
                )
            session = await self._stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await asyncio.wait_for(session.initialize(), timeout=cfg.timeout_seconds)
            self._sessions[server_name] = session
            listed = await asyncio.wait_for(session.list_tools(), timeout=cfg.timeout_seconds)
            allowed = set(cfg.allowed_tools) if cfg.allowed_tools is not None else None
            for remote_tool in getattr(listed, "tools", None) or []:
                if allowed is not None and remote_tool.name not in allowed:
                    continue
                discovered.append(self._wrap_tool(server_name, cfg, remote_tool))
        return discovered

    def _invoke_remote(
        self, server_name: str, tool_name: str, timeout_seconds: float, arguments: dict[str, Any]
    ) -> str:
        if self._loop is None or server_name not in self._sessions:
            raise ToolException(f"MCP server '{server_name}' is not connected")
        session = self._sessions[server_name]

        async def _call() -> Any:
            return await asyncio.wait_for(
                session.call_tool(tool_name, arguments=arguments),
                timeout=timeout_seconds,
            )

        future = asyncio.run_coroutine_threadsafe(_call(), self._loop)
        try:
            result = future.result(timeout=timeout_seconds + 2.0)
        except (TimeoutError, concurrent.futures.TimeoutError) as exc:
            raise ToolException(
                f"MCP tool {server_name}/{tool_name} timed out after {timeout_seconds}s"
            ) from exc
        except Exception as exc:
            raise ToolException(
                f"MCP tool {server_name}/{tool_name} failed: {type(exc).__name__}: {exc}"
            ) from exc
        return format_mcp_call_result(result)

    def _wrap_tool(
        self, server_name: str, cfg: MCPServerConfig, remote_tool: Any
    ) -> StructuredTool:
        tool_name = str(remote_tool.name)
        namespaced = make_namespaced_tool_name(server_name, tool_name)
        description = (
            f"[MCP:{server_name}] {getattr(remote_tool, 'description', '') or tool_name}"
        ).strip()
        args_model = schema_to_pydantic_model(
            f"{sanitize_tool_segment(server_name)}_{sanitize_tool_segment(tool_name)}_Args",
            getattr(remote_tool, "inputSchema", None),
        )

        def _runner(**kwargs: Any) -> Any:
            cleaned_args = {k: v for k, v in kwargs.items() if v is not None}
            denied = check_mcp_approval(
                server_name=server_name,
                tool_name=tool_name,
                namespaced_name=namespaced,
                arguments=cleaned_args,
                read_only=cfg.read_only,
                approval_mode=self._approval_mode,
                approval_handler=self._approval_handler,
            )
            if denied is not None:
                return json.dumps(denied, ensure_ascii=False)
            return self._invoke_remote(server_name, tool_name, cfg.timeout_seconds, cleaned_args)

        return StructuredTool.from_function(
            func=_runner,
            name=namespaced,
            description=description,
            args_schema=args_model,
            handle_tool_error=True,
            handle_validation_error="Invalid MCP tool arguments. Check the tool schema and retry.",
        )
