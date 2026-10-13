"""Command risk classification and synchronous human approval contracts."""

import re
from dataclasses import dataclass

RISK_PATTERNS = [
    (r"(?:^|&&|\|\||;)\s*(?:python\s+-m\s+)?pip\s+install\b", "Python package installation"),
    (r"(?:^|&&|\|\||;)\s*uv\s+add\b", "Project dependency change with uv add"),
    (r"(?:^|&&|\|\||;)\s*uv\s+sync\b", "Dependency synchronization with uv sync"),
    (r"(?:^|&&|\|\||;)\s*uv\s+pip\s+install\b", "Python package installation with uv pip"),
    (r"(?:^|&&|\|\||;)\s*npm\s+install\b", "Node package installation"),
    (r"(?:^|&&|\|\||;)\s*pnpm\s+install\b", "Node package installation"),
    (r"(?:^|&&|\|\||;)\s*yarn\s+(?:install\b|add\b)", "Node package installation"),
    (r"(?:^|&&|\|\||;)\s*(?:curl|wget)\b", "Network download command"),
    (r"(?:^|&&|\|\||;)\s*uvicorn\b", "Long-running development server"),
    (r"(?:^|&&|\|\||;)\s*python\s+-m\s+http\.server\b", "Long-running development server"),
]

VALID_APPROVAL_MODES = {"inline", "auto", "deny"}


def classify_command_risk(command: str) -> str | None:
    """Return the first matching risk reason, or None for an unclassified command.

    These patterns are a heuristic, not a shell parser or an OS sandbox.
    """
    for pattern, reason in RISK_PATTERNS:
        if re.search(pattern, command):
            return reason
    return None


@dataclass(frozen=True)
class ApprovalRequest:
    id: str
    command: str
    risk_reason: str
    tool_name: str = "BashTool"


@dataclass(frozen=True)
class ApprovalDecision:
    approved: bool
    reason: str = ""


def normalize_approval_mode(mode: str | None) -> str:
    """Normalize a mode, defaulting missing or invalid values to inline."""
    normalized = mode.strip().lower() if mode is not None else "inline"
    return normalized if normalized in VALID_APPROVAL_MODES else "inline"
