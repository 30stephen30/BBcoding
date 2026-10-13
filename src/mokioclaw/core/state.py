from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .approval import ApprovalDecision, ApprovalRequest, normalize_approval_mode
from .checkpoint import normalize_checkpoint_mode
from .trace import normalize_trace_mode


@dataclass(frozen=True)
class RuntimeState:
    """Shared runtime state; workspace is created and stored as an absolute path."""

    workspace: Path
    checkpoint_mode: str | None = "off"
    trace_mode: str | None = "off"
    trace_id: str | None = None
    approval_mode: str | None = "inline"
    approval_handler: Callable[[ApprovalRequest], ApprovalDecision] | None = None
    resume_from: Path | None = None

    def __post_init__(self) -> None:
        workspace = Path(self.workspace).expanduser().resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        if not workspace.is_dir():
            raise ValueError(f"Workspace is not a directory: {workspace}")
        object.__setattr__(self, "workspace", workspace)


def create_runtime(
    workspace: Path | str,
    *,
    approval_mode: str | None = "inline",
    approval_handler: Callable[[ApprovalRequest], ApprovalDecision] | None = None,
    checkpoint_mode: str | None = "light",
    resume_from: Path | str | None = None,
    trace_mode: str | None = "on",
) -> RuntimeState:
    """Bind run configuration; a resumed run operates in the saved workspace."""
    resume_path = Path(resume_from).expanduser().resolve() if resume_from is not None else None
    return RuntimeState(
        workspace=resume_path if resume_path is not None else Path(workspace),
        approval_mode=normalize_approval_mode(approval_mode),
        approval_handler=approval_handler,
        checkpoint_mode=normalize_checkpoint_mode(checkpoint_mode),
        resume_from=resume_path,
        trace_mode=normalize_trace_mode(trace_mode),
    )
