"""Persistent per-workspace session state for the entry workflow.

Session data lives under ``<workspace>/.mokioclaw/session/``: a machine-readable
``session.json`` plus a human-readable ``SESSION_SUMMARY.md``. The context builder
feeds intent_router_node and chat_responder_node so they can tell whether the
latest input continues prior workspace work.
"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

SESSION_ROOT = ".mokioclaw/session"
SESSION_FILE = "session.json"
SESSION_SUMMARY_FILE = "SESSION_SUMMARY.md"
MAX_SESSION_CONTEXT = 7000
MAX_TURN_CONTENT = 4000

_MAX_RECENT_TURNS = 100
_MAX_CONTEXT_TURNS = 10
_MAX_CONTEXT_FILES = 30
_MAX_TURN_SUMMARY = 2000
_MAX_CONTEXT_LINE = 600
_MAX_FILE_LINE = 160
_VALID_ROUTES = {"chat", "workflow"}


def _session_dir(workspace: Path) -> Path:
    return Path(workspace) / SESSION_ROOT


def _session_path(workspace: Path) -> Path:
    return _session_dir(workspace) / SESSION_FILE


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _shorten(text: str, limit: int) -> str:
    """Truncate text to the character budget, keeping a readable prefix."""
    if limit < 0:
        raise ValueError("limit must be >= 0")
    if len(text) <= limit:
        return text
    if limit < 3:
        return "." * limit
    return text[: limit - 3] + "..."


def _valid_session(payload: Any) -> bool:
    return (
        isinstance(payload, dict)
        and isinstance(payload.get("session_id"), str)
        and bool(payload["session_id"])
        and isinstance(payload.get("turn_index"), int)
        and isinstance(payload.get("recent_turns"), list)
    )


def _backup_corrupt_session(path: Path) -> None:
    """Preserve an unreadable session file instead of silently discarding it."""
    try:
        backup = path.with_name(
            f"{SESSION_FILE}.corrupt-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')}"
        )
        os.replace(path, backup)
    except OSError:
        pass


def load_or_create_session(workspace: Path) -> dict:
    """加载或创建 session.json，包含 session_id, turn_index, recent_turns"""
    path = _session_path(workspace)
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if _valid_session(payload):
                return payload
        except (OSError, ValueError, TypeError):
            pass
        _backup_corrupt_session(path)
    session = {
        "session_id": str(uuid4()),
        "turn_index": 0,
        "recent_turns": [],
        "created_at": _now(),
        "updated_at": _now(),
    }
    save_session(workspace, session)
    return session


def _trim_turns(session: dict) -> None:
    turns = session["recent_turns"]
    if len(turns) > _MAX_RECENT_TURNS:
        del turns[:- _MAX_RECENT_TURNS]


def append_user_turn(session, content: str) -> int:
    """记录用户输入，返回 turn 编号"""
    turn = int(session.get("turn_index", 0)) + 1
    session["turn_index"] = turn
    session["recent_turns"].append(
        {
            "turn": turn,
            "role": "user",
            "content": _shorten(content, MAX_TURN_CONTENT),
            "timestamp": _now(),
        }
    )
    session["updated_at"] = _now()
    _trim_turns(session)
    return turn


def append_assistant_turn(session, *, turn, route, content, summary="") -> None:
    """记录助手回复，route="chat"|"workflow" """
    if route not in _VALID_ROUTES:
        raise ValueError("route must be 'chat' or 'workflow'")
    turn = int(turn)
    if int(session.get("turn_index", 0)) < turn:
        session["turn_index"] = turn
    session["recent_turns"].append(
        {
            "turn": turn,
            "role": "assistant",
            "route": route,
            "content": _shorten(content, MAX_TURN_CONTENT),
            "summary": _shorten(summary, _MAX_TURN_SUMMARY),
            "timestamp": _now(),
        }
    )
    session["updated_at"] = _now()
    _trim_turns(session)


def _render_summary(session: dict) -> str:
    lines = [
        f"# 会话摘要 {session.get('session_id', '')}",
        "",
        f"- 轮次: {session.get('turn_index', 0)}",
        f"- 创建时间: {session.get('created_at', '')}",
        f"- 更新时间: {session.get('updated_at', '')}",
        "",
        "## 最近对话",
    ]
    turns = session.get("recent_turns", [])[-_MAX_CONTEXT_TURNS:]
    if not turns:
        lines.append("（暂无对话）")
    for turn in turns:
        role = turn.get("role", "?")
        route = turn.get("route", "")
        label = f"{role}/{route}" if route else role
        text = turn.get("summary", "") or turn.get("content", "")
        lines.append(f"- {turn.get('turn', '?')}. [{label}] {_shorten(text, _MAX_CONTEXT_LINE)}")
    return "\n".join(lines) + "\n"


def save_session(workspace, session) -> dict:
    """保存 session.json，同时生成 SESSION_SUMMARY.md"""
    session["updated_at"] = _now()
    session_dir = _session_dir(workspace)
    session_dir.mkdir(parents=True, exist_ok=True)
    path = _session_path(workspace)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
    (session_dir / SESSION_SUMMARY_FILE).write_text(_render_summary(session), encoding="utf-8")
    return session


def _is_link(path: Path) -> bool:
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


# 文件清单跳过的大目录：虚拟环境/依赖/缓存不属于会话上下文的工作区证据，
# 且遍历它们会把 build_session_context 拖慢到分钟级。
_IGNORED_DIRS = frozenset({
    ".git", ".mokioclaw", ".venv", "venv", "node_modules", "__pycache__",
    ".idea", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".cache",
})


def _excluded(parts: tuple[str, ...]) -> bool:
    lowered = tuple(part.lower() for part in parts)
    return any(part in _IGNORED_DIRS for part in lowered)


def _recent_files(workspace: Path, *, limit: int = _MAX_CONTEXT_FILES) -> list[str]:
    """Most recently modified regular files, excluding project and session metadata."""
    root = Path(workspace)
    if not root.is_dir():
        return []
    candidates: list[tuple[float, str]] = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        base = Path(directory)
        dirs[:] = sorted(
            name
            for name in dirs
            if not _is_link(base / name)
            and not _excluded((base / name).relative_to(root).parts)
        )
        for name in sorted(files):
            path = base / name
            relative = path.relative_to(root)
            if path.is_symlink() or _excluded(relative.parts):
                continue
            try:
                candidates.append((path.stat().st_mtime, relative.as_posix()))
            except OSError:
                continue
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [name for _, name in candidates[:limit]]


def _render_files(workspace: Path) -> str:
    files = _recent_files(workspace)
    if not files:
        return "workspace_files: []"
    lines = ["workspace_files:"]
    for name in files:
        lines.append(f"- {_shorten(name, _MAX_FILE_LINE)}")
    return "\n".join(lines)


def _render_turns(session: dict) -> str:
    turns = session.get("recent_turns", [])[-_MAX_CONTEXT_TURNS:]
    if not turns:
        return "recent_turns: []"
    lines = ["recent_turns:"]
    for turn in turns:
        role = turn.get("role", "?")
        route = turn.get("route", "")
        label = f"{role}/{route}" if route else role
        text = turn.get("summary", "") or turn.get("content", "")
        lines.append(
            f"- turn {turn.get('turn', '?')} [{label}]: {_shorten(text, _MAX_CONTEXT_LINE)}"
        )
    return "\n".join(lines)


def _fit_context(header: str, files: str, turns: str, limit: int) -> str:
    """Trim the context down to the budget, sacrificing oldest turns before files."""

    def render(file_lines, turn_lines) -> str:
        return "\n\n".join([header, "\n".join(file_lines), "\n".join(turn_lines)])

    def drop_oldest(lines: list[str]) -> None:
        if len(lines) > 1:
            del lines[1]  # keep the section header at index 0

    def shorten_entries(lines: list[str], budget: int) -> bool:
        changed = False
        for index in range(1, len(lines)):
            prefix, sep, body = lines[index].partition(": ")
            if not sep:
                continue
            shortened = _shorten(body, budget)
            if len(shortened) < len(body):
                lines[index] = prefix + ": " + shortened
                changed = True
        return changed

    file_lines = files.splitlines()
    turn_lines = turns.splitlines()
    if len(render(file_lines, turn_lines)) <= limit:
        return render(file_lines, turn_lines)
    while len(render(file_lines, turn_lines)) > limit and len(turn_lines) > 1:
        drop_oldest(turn_lines)
    while len(render(file_lines, turn_lines)) > limit and shorten_entries(turn_lines, 200):
        pass
    while len(render(file_lines, turn_lines)) > limit and len(file_lines) > 1:
        drop_oldest(file_lines)
    while len(render(file_lines, turn_lines)) > limit and shorten_entries(file_lines, 80):
        pass
    return _shorten(render(file_lines, turn_lines), limit)


def build_session_context(workspace, session=None) -> str:
    """构建 session 上下文字符串，供 intent_router 和 chat_responder 使用：
    - 包含 session_id, turn_index
    - workspace 文件清单（最近 30 个文件）
    - 最近 10 轮对话的摘要
    - 总长度不超过 MAX_SESSION_CONTEXT
    """
    if session is None:
        session = load_or_create_session(workspace)
    header = (
        f"session_id: {session.get('session_id', '')}\n"
        f"turn_index: {session.get('turn_index', 0)}"
    )
    files = _render_files(workspace)
    turns = _render_turns(session)
    context = "\n\n".join([header, files, turns])
    if len(context) > MAX_SESSION_CONTEXT:
        context = _fit_context(header, files, turns, MAX_SESSION_CONTEXT)
    return context
