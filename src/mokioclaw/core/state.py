from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimeState:
    """Shared runtime state; workspace is created and stored as an absolute path."""

    workspace: Path

    def __post_init__(self) -> None:
        workspace = Path(self.workspace).expanduser().resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        if not workspace.is_dir():
            raise ValueError(f"Workspace is not a directory: {workspace}")
        object.__setattr__(self, "workspace", workspace)
