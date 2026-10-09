"""Durable workspace notes for specialist agents."""

from dataclasses import dataclass

from langchain_core.tools import ToolException

from mokioclaw.core.paths import require_file, resolve_workspace_path
from mokioclaw.core.state import RuntimeState

NOTEPAD_PATH = ".mokioclaw/notepad.md"


@dataclass
class NotepadAppendTool:
    state: RuntimeState

    def run(self, content: str) -> str:
        """Append durable findings, decisions, blockers or next steps to workspace notes."""
        if not content.strip():
            raise ToolException("Note content must not be empty")
        path = resolve_workspace_path(self.state, NOTEPAD_PATH)
        try:
            if path.exists():
                require_file(self.state, NOTEPAD_PATH)
            path.parent.mkdir(parents=True, exist_ok=True)
            path = resolve_workspace_path(self.state, NOTEPAD_PATH)
            with path.open("a", encoding="utf-8", newline="") as handle:
                handle.write(content.rstrip("\r\n") + "\n")
            return f"Appended note to {NOTEPAD_PATH}"
        except (OSError, UnicodeError) as exc:
            raise ToolException(f"Cannot append workspace note: {exc}") from exc


@dataclass
class NotepadReadTool:
    state: RuntimeState

    def run(self) -> str:
        """Read the durable workspace notes to recover prior implementation context."""
        path = resolve_workspace_path(self.state, NOTEPAD_PATH)
        if not path.exists():
            return "No notes recorded."
        path = require_file(self.state, NOTEPAD_PATH)
        try:
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ToolException(f"Cannot read workspace notes: {exc}") from exc
