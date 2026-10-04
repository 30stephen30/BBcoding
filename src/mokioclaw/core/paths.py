from pathlib import Path

from langchain_core.tools import ToolException

from .state import RuntimeState


def resolve_workspace_path(state: RuntimeState, file_path: str | Path) -> Path:
    """Resolve relative/absolute paths and reject escapes, including symlink targets."""
    try:
        path = Path(file_path).expanduser()
        if not path.is_absolute():
            path = state.workspace / path
        path = path.resolve()
        if not path.is_relative_to(state.workspace):
            raise ToolException(f"Path is outside workspace: {file_path}")
        # Alternate data streams on Windows bypass ordinary file semantics.
        if any(":" in part for part in path.relative_to(state.workspace).parts):
            raise ToolException(f"Alternate data streams are not supported: {file_path}")
        return path
    except (OSError, RuntimeError, ValueError) as exc:
        raise ToolException(f"Invalid workspace path: {file_path}") from exc


def require_file(state: RuntimeState, file_path: str | Path) -> Path:
    path = resolve_workspace_path(state, file_path)
    if not path.is_file():
        raise ToolException(f"File does not exist or is not a regular file: {file_path}")
    if path.stat().st_nlink > 1:
        raise ToolException(f"Hard-linked files are not supported: {file_path}")
    return path
