import fnmatch
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from langchain_core.tools import ToolException

from mokioclaw.core.paths import require_file, resolve_workspace_path
from mokioclaw.core.state import RuntimeState

_IGNORED_GREP_DIRS = frozenset(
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


def _matches_glob(relative: Path, pattern: str) -> bool:
    pattern = pattern.replace("\\", "/")
    if "/" not in pattern:
        return fnmatch.fnmatchcase(relative.name, pattern)
    path = PurePosixPath(relative.as_posix())
    while True:
        if path.match(pattern):
            return True
        if not pattern.startswith("**/"):
            return False
        pattern = pattern[3:]


@dataclass
class GrepTool:
    state: RuntimeState

    def run(
        self,
        pattern: str,
        path: str = ".",
        glob: str = "*",
        head_limit: int = 100,
        ignore_case: bool = False,
    ) -> str:
        """Search UTF-8 files using a line-based regex; return relative-path:line:text matches."""
        root = resolve_workspace_path(self.state, path)
        if head_limit < 1:
            raise ToolException("head_limit must be >= 1")
        try:
            regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        except re.error as exc:
            raise ToolException(f"Invalid regular expression: {exc}") from exc
        if not root.exists():
            raise ToolException(f"Search path does not exist: {path}")
        matches: list[str] = []
        for candidate in self._files(root):
            relative = candidate.relative_to(root if root.is_dir() else root.parent)
            if not _matches_glob(relative, glob):
                continue
            try:
                candidate = require_file(self.state, candidate)
                with candidate.open("r", encoding="utf-8") as handle:
                    for number, line in enumerate(handle, start=1):
                        if "\x00" in line:
                            break
                        if regex.search(line):
                            if len(matches) == head_limit:
                                return "\n".join(matches) + "\n[results truncated]"
                            label = candidate.relative_to(self.state.workspace).as_posix()
                            matches.append(f"{label}:{number}:{line.rstrip(chr(10) + chr(13))}")
            except (ToolException, OSError, UnicodeError):
                # Unsafe links, unreadable files and non-UTF-8/binary files are skipped.
                continue
        return "\n".join(matches) if matches else "No matches found."

    def _files(self, root: Path):
        if root.is_file():
            yield require_file(self.state, root)
            return
        if not root.is_dir():
            raise ToolException(f"Search path is not a file or directory: {root}")
        for current, directories, files in os.walk(root, followlinks=False):
            safe_directories = []
            for name in sorted(directories):
                if name.lower() in _IGNORED_GREP_DIRS:
                    continue
                candidate = Path(current) / name
                try:
                    resolve_workspace_path(self.state, candidate)
                except ToolException:
                    continue
                if candidate.is_symlink() or getattr(candidate, "is_junction", lambda: False)():
                    continue
                safe_directories.append(name)
            directories[:] = safe_directories
            for name in sorted(files):
                yield Path(current) / name
