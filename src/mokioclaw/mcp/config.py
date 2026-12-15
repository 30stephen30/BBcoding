"""Schema validation and discovery for MCP server configurations."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from mokioclaw.core.state import RuntimeState

DEFAULT_MCP_CONFIG_REL = ".mokioclaw/mcp.json"
_SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_env_placeholders(value: str) -> str:
    """Resolve ${VAR} placeholders from the current process environment in memory only."""
    return _ENV_PLACEHOLDER_RE.sub(lambda match: os.getenv(match.group(1), ""), value)


class MCPServerConfig(BaseModel):
    """Configuration for a single external MCP server."""

    transport: Literal["stdio", "streamable_http"] = "stdio"
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    read_only: bool = False
    timeout_seconds: float = Field(default=30.0, gt=0)
    enabled: bool = True
    allowed_tools: list[str] | None = None

    @model_validator(mode="after")
    def _validate_transport_fields(self) -> MCPServerConfig:
        if self.transport == "stdio":
            if not self.command or not self.command.strip():
                raise ValueError("stdio MCP server requires a non-empty 'command'")
        elif self.transport == "streamable_http":
            if not self.url or not self.url.strip().startswith(("http://", "https://")):
                raise ValueError("streamable_http MCP server requires an http(s) 'url'")
        return self

    def resolved_env(self) -> dict[str, str]:
        return {key: expand_env_placeholders(val) for key, val in self.env.items()}

    def resolved_args(self) -> list[str]:
        return [expand_env_placeholders(arg) for arg in self.args]

    def resolved_headers(self) -> dict[str, str]:
        return {key: expand_env_placeholders(val) for key, val in self.headers.items()}


class MCPConfig(BaseModel):
    """Standard mcpServers configuration file schema."""

    mcpServers: dict[str, MCPServerConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_server_names(self) -> MCPConfig:
        for name in self.mcpServers:
            if not _SERVER_NAME_RE.fullmatch(name):
                raise ValueError(
                    f"Invalid MCP server name {name!r}; use 1-64 chars of [A-Za-z0-9_-]"
                )
        return self


def resolve_mcp_config_path(state: RuntimeState) -> Path | None:
    """Discover MCP config: explicit RuntimeState > MOKIOCLAW_MCP_CONFIG > workspace default."""
    if state.mcp_config is not None:
        path = Path(state.mcp_config).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Configured MCP config file does not exist: {path}")
        return path
    env_path = os.getenv("MOKIOCLAW_MCP_CONFIG", "").strip()
    if env_path:
        path = Path(env_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"MOKIOCLAW_MCP_CONFIG file does not exist: {path}")
        return path
    default_path = state.workspace / DEFAULT_MCP_CONFIG_REL
    return default_path if default_path.is_file() else None


def load_mcp_config(path: Path) -> MCPConfig:
    """Parse and validate a JSON MCP server config file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("MCP config root must be a JSON object")
    return MCPConfig.model_validate(raw)
