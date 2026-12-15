"""Read-only workspace file discovery with glob matching and safe directory pruning."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from langchain_core.tools import ToolException

from mokioclaw.core.paths import require_file, resolve_workspace_path
from mokioclaw.core.state import RuntimeState

from .grep_tool import _matches_glob

IGNORED_SEARCH_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".idea",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".cache",
        ".mokioclaw",
    }
)


def _is_link(path: Path) -> bool:
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


@dataclass
class GlobTool:
    state: RuntimeState

    def run(self, pattern: str = "**/*", path: str = ".", head_limit: int = 200) -> str:
        """List regular files inside workspace matching a glob pattern."""
        if not pattern or not pattern.strip():
            raise ToolException("pattern must not be empty")
        if head_limit < 1:
            raise ToolException("head_limit must be >= 1")
        root = resolve_workspace_path(self.state, path)
        if not root.exists():
            raise ToolException(f"Search path does not exist: {path}")
        if root.is_file():
            safe_file = require_file(self.state, root)
            rel = safe_file.relative_to(self.state.workspace)
            return rel.as_posix() if _matches_glob(rel, pattern) else "No matching files found."
        if not root.is_dir():
            raise ToolException(f"Search path is not a file or directory: {path}")

        matches: list[str] = []
        truncated = False
        for current, directories, files in os.walk(root, followlinks=False):
            safe_dirs = []
            for name in sorted(directories):
                if name.lower() in IGNORED_SEARCH_DIRS:
                    continue
                candidate = Path(current) / name
                if _is_link(candidate):
                    continue
                try:
                    resolve_workspace_path(self.state, candidate)
                except ToolException:
                    continue
                safe_dirs.append(name)
            directories[:] = safe_dirs

            for name in sorted(files):
                candidate = Path(current) / name
                if _is_link(candidate):
                    continue
                try:
                    safe = require_file(self.state, candidate)
                except ToolException:
                    continue
                relative_to_root = safe.relative_to(root)
                if not _matches_glob(relative_to_root, pattern):
                    continue
                if len(matches) == head_limit:
                    truncated = True
                    break
                matches.append(safe.relative_to(self.state.workspace).as_posix())
            if truncated:
                break

        if not matches:
            return "No matching files found."
        if truncated:
            return "\n".join(matches) + "\n[results truncated]"
        return "\n".join(matches)
