"""Command risk classification and synchronous human approval contracts."""

import re
from dataclasses import dataclass

# Ordered from most specific / highest severity to general medium-risk patterns.
RISK_RULES: list[tuple[str, str, str]] = [
    # High-risk remote script execution (must precede generic curl/wget)
    (
        r"(?:^|&&|\|\||;)\s*(?:curl|wget)\b[^;&\n]*\|\s*(?:sh|bash|zsh|pwsh|powershell)\b",
        "high",
        "Remote script download and execution",
    ),
    (
        r"(?:^|&&|\|\||;|\|)\s*(?:Invoke-Expression|iex)\b",
        "high",
        "Dynamic PowerShell code execution",
    ),
    # High-risk destructive file/filesystem operations
    (
        r"(?:^|&&|\|\||;)\s*rm\s+(?:-[^\s]*[rf][^\s]*\s*|--recursive\b|--force\b)",
        "high",
        "Destructive file deletion (rm)",
    ),
    (
        r"(?:^|&&|\|\||;)\s*(?:del|erase)\s+(?:/[fqsp]\b|.*(?:/[fs]\b))",
        "high",
        "Destructive Windows file deletion (del)",
    ),
    (
        r"(?:^|&&|\|\||;)\s*(?:rd|rmdir)\s+.*(?:/s\b|/q\b)",
        "high",
        "Destructive Windows directory deletion (rmdir)",
    ),
    (
        r"(?:^|&&|\|\||;)\s*Remove-Item\b.*(?:-Recurse\b|-Force\b)",
        "high",
        "Destructive PowerShell deletion (Remove-Item)",
    ),
    # High-risk Git history/worktree destruction
    (
        r"(?:^|&&|\|\||;)\s*git\s+reset\s+--hard\b",
        "high",
        "Destructive Git reset (--hard)",
    ),
    (
        r"(?:^|&&|\|\||;)\s*git\s+clean\b[^\n;&]*-[^\s]*f",
        "high",
        "Destructive Git clean (-f)",
    ),
    (
        r"(?:^|&&|\|\||;)\s*git\s+push\b[^\n;&]*(?:--force\b|--force-with-lease\b|\s-f\b)",
        "high",
        "Force Git push",
    ),
    # High-risk system/permission/disk operations
    (
        r"(?:^|&&|\|\||;)\s*chmod\s+(?:-R\s+)?777\b",
        "high",
        "Overly permissive chmod 777",
    ),
    (
        r"(?:^|&&|\|\||;)\s*(?:mkfs(?:\.\w+)?|dd\s+if=)\b",
        "high",
        "Raw disk or filesystem modification",
    ),
    # Medium-risk dependency / network / server commands
    (
        r"(?:^|&&|\|\||;)\s*(?:python\s+-m\s+)?pip\s+install\b",
        "medium",
        "Python package installation",
    ),
    (
        r"(?:^|&&|\|\||;)\s*uv\s+add\b",
        "medium",
        "Project dependency change with uv add",
    ),
    (
        r"(?:^|&&|\|\||;)\s*uv\s+sync\b",
        "medium",
        "Dependency synchronization with uv sync",
    ),
    (
        r"(?:^|&&|\|\||;)\s*uv\s+pip\s+install\b",
        "medium",
        "Python package installation with uv pip",
    ),
    (
        r"(?:^|&&|\|\||;)\s*npm\s+install\b",
        "medium",
        "Node package installation",
    ),
    (
        r"(?:^|&&|\|\||;)\s*pnpm\s+install\b",
        "medium",
        "Node package installation",
    ),
    (
        r"(?:^|&&|\|\||;)\s*yarn\s+(?:install\b|add\b)",
        "medium",
        "Node package installation",
    ),
    (
        r"(?:^|&&|\|\||;)\s*(?:curl|wget|Invoke-WebRequest|iwr)\b",
        "medium",
        "Network download command",
    ),
    (
        r"(?:^|&&|\|\||;)\s*uvicorn\b",
        "medium",
        "Long-running development server",
    ),
    (
        r"(?:^|&&|\|\||;)\s*python\s+-m\s+http\.server\b",
        "medium",
        "Long-running development server",
    ),
]

RISK_PATTERNS = [(pattern, reason) for pattern, _, reason in RISK_RULES]

VALID_APPROVAL_MODES = {"inline", "auto", "deny"}


def classify_command_risk_detail(command: str) -> tuple[str, str] | None:
    """Return (risk_level, reason) for the first matching rule, or None."""
    for pattern, level, reason in RISK_RULES:
        if re.search(pattern, command, re.IGNORECASE):
            return level, reason
    return None


def classify_command_risk(command: str) -> str | None:
    """Return the first matching risk reason, or None for an unclassified command.

    These patterns are a heuristic, not a shell parser or an OS sandbox.
    """
    detail = classify_command_risk_detail(command)
    return detail[1] if detail is not None else None


@dataclass(frozen=True)
class ApprovalRequest:
    id: str
    command: str
    risk_reason: str
    tool_name: str = "BashTool"
    risk_level: str = "medium"


@dataclass(frozen=True)
class ApprovalDecision:
    approved: bool
    reason: str = ""


def normalize_approval_mode(mode: str | None) -> str:
    """Normalize a mode, defaulting missing or invalid values to inline."""
    normalized = mode.strip().lower() if mode is not None else "inline"
    return normalized if normalized in VALID_APPROVAL_MODES else "inline"
