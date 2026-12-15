from dataclasses import dataclass
from itertools import islice

from langchain_core.tools import ToolException

from mokioclaw.core.paths import require_file, resolve_workspace_path
from mokioclaw.core.state import RuntimeState


@dataclass
class FileReadTool:
    state: RuntimeState

    def run(
        self,
        file_path: str,
        offset: int = 0,
        limit: int = 2000,
        line_numbers: bool = False,
    ) -> str:
        """Read UTF-8 text inside workspace; offset is zero-based, limit counts lines."""
        path = require_file(self.state, file_path)
        if offset < 0 or limit < 1:
            raise ToolException("offset must be >= 0 and limit must be >= 1")
        try:
            with path.open("r", encoding="utf-8", newline="") as handle:
                lines = list(islice(handle, offset, offset + limit))
                if not line_numbers:
                    return "".join(lines)
                return "".join(
                    f"{offset + idx + 1}| {line}" for idx, line in enumerate(lines)
                )
        except (OSError, UnicodeError) as exc:
            raise ToolException(f"Cannot read {file_path}: {exc}") from exc


@dataclass
class FileWriteTool:
    state: RuntimeState

    def run(self, file_path: str, content: str) -> str:
        """Create or overwrite a UTF-8 file inside workspace, creating parent directories."""
        path = resolve_workspace_path(self.state, file_path)
        try:
            if path.exists():
                require_file(self.state, file_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path = resolve_workspace_path(self.state, file_path)
            with path.open("w", encoding="utf-8", newline="") as handle:
                handle.write(content)
            return f"Wrote {len(content.encode('utf-8'))} bytes to {file_path}"
        except (OSError, UnicodeError) as exc:
            raise ToolException(f"Cannot write {file_path}: {exc}") from exc


@dataclass
class FileEditTool:
    state: RuntimeState

    def run(self, file_path: str, old_text: str, new_text: str) -> str:
        """Replace exactly one literal text occurrence; reject zero or multiple matches."""
        path = require_file(self.state, file_path)
        if not old_text:
            raise ToolException("old_text must not be empty")
        try:
            with path.open("r", encoding="utf-8", newline="") as handle:
                content = handle.read()
            index = content.find(old_text)
            if index == -1:
                raise ToolException("old_text was not found; file was not changed")
            if content.find(old_text, index + 1) != -1:
                raise ToolException("old_text matches multiple locations; file was not changed")
            updated = content[:index] + new_text + content[index + len(old_text) :]
            resolve_workspace_path(self.state, file_path)
            with path.open("w", encoding="utf-8", newline="") as handle:
                handle.write(updated)
            return f"Edited {file_path}"
        except (OSError, UnicodeError) as exc:
            raise ToolException(f"Cannot edit {file_path}: {exc}") from exc
