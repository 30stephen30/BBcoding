"""Persist workflow recovery context and independent Git workspace snapshots."""

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    message_to_dict,
    messages_from_dict,
)

VALID_CHECKPOINT_MODES = {"light", "strict", "off"}


def normalize_checkpoint_mode(mode: str | None) -> str:
    normalized = mode.strip().lower() if mode is not None else "light"
    return normalized if normalized in VALID_CHECKPOINT_MODES else "light"


def resume_command(workspace: Path) -> str:
    path = str(workspace)
    quoted = subprocess.list2cmdline([path]) if os.name == "nt" else shlex.quote(path)
    return f"mokioclaw --resume {quoted}"


def _json_value(value: Any) -> Any:
    if isinstance(value, BaseMessage):
        return message_to_dict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


# 快照/恢复跳过的大目录：虚拟环境、依赖与缓存不属于工作产物，
# 纳入会把每次 checkpoint 拖到分钟级（数千文件逐个 git hash-object）。
_IGNORED_DIRS = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".idea",
    ".pytest_cache", ".ruff_cache", ".mypy_cache", ".cache",
})


def _excluded(parts: tuple[str, ...]) -> bool:
    lowered = tuple(part.lower() for part in parts)
    return any(part in _IGNORED_DIRS for part in lowered) or (
        len(lowered) >= 2 and lowered[0] == ".mokioclaw"
        and lowered[1] in {"checkpoints", "traces"}
    )


def _is_link(path: Path) -> bool:
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def workspace_manifest(workspace: Path) -> list[dict]:
    """List regular files with hashes, excluding snapshot metadata and symlinks."""
    manifest = []
    for directory, dirs, files in os.walk(workspace, followlinks=False):
        base = Path(directory)
        dirs[:] = sorted(
            name for name in dirs
            if not _is_link(base / name)
            and not _excluded((base / name).relative_to(workspace).parts)
        )
        for name in sorted(files):
            path = base / name
            relative = path.relative_to(workspace)
            if path.is_symlink() or _excluded(relative.parts) or not path.is_file():
                continue
            content = path.read_bytes()
            manifest.append({
                "path": relative.as_posix(),
                "size": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            })
    return sorted(manifest, key=lambda item: item["path"])


def _git(
    workspace: Path,
    root: Path,
    *args: str,
    data: bytes | None = None,
    extra_env: dict[str, str] | None = None,
) -> bytes:
    executable = shutil.which("git")
    if executable is None:
        raise RuntimeError("Git is required for checkpoint workspace snapshots")
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    environment.update(
        GIT_AUTHOR_NAME="MokioClaw", GIT_AUTHOR_EMAIL="checkpoint@mokioclaw.local",
        GIT_COMMITTER_NAME="MokioClaw", GIT_COMMITTER_EMAIL="checkpoint@mokioclaw.local",
        GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
    )
    if extra_env:
        environment.update(extra_env)
    command = [executable, "-c", "core.autocrlf=false", "-c", "core.safecrlf=false"]
    if args[0] == "init":
        command.extend([*args, str(root / "snapshot.git")])
    else:
        command.extend([f"--git-dir={root / 'snapshot.git'}", f"--work-tree={workspace}", *args])
    result = subprocess.run(
        command,
        input=data, capture_output=True, env=environment, check=False,
        **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}),
    )
    if result.returncode:
        detail = result.stderr.decode(errors="replace")
        raise RuntimeError(f"Checkpoint Git operation failed: {detail}")
    return result.stdout


def _store_git_object(root: Path, kind: str, content: bytes) -> bytes:
    """Write a standard SHA-1 loose Git object directly to avoid N subprocess spawns."""
    header = f"{kind} {len(content)}\0".encode("ascii")
    raw = header + content
    object_id = hashlib.sha1(raw).hexdigest()
    obj_path = root / "snapshot.git" / "objects" / object_id[:2] / object_id[2:]
    if not obj_path.exists():
        obj_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = obj_path.with_suffix(f".tmp-{os.getpid()}")
        tmp_path.write_bytes(zlib.compress(raw, level=1))
        tmp_path.replace(obj_path)
    return object_id.encode("ascii")


def _store_git_blob(root: Path, content: bytes) -> bytes:
    return _store_git_object(root, "blob", content)


def snapshot_workspace_git(workspace: Path, root: Path, manifest: list[dict]) -> str:
    """Commit a separate snapshot without touching the project's index or HEAD."""
    if not (root / "snapshot.git" / "HEAD").exists():
        _git(workspace, root, "init", "--bare")
    index = bytearray()
    for item in manifest:
        path = workspace / item["path"]
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != item["sha256"]:
            raise RuntimeError(f"Workspace changed during checkpoint: {item['path']}")
        object_id = _store_git_blob(root, content)
        mode = b"100755" if os.name != "nt" and path.stat().st_mode & 0o111 else b"100644"
        index.extend(mode + b" " + object_id + b"\t" + item["path"].encode("utf-8") + b"\0")
    tmp_index = root / "snapshot.git" / f"index.tmp-{os.getpid()}"
    tmp_index.unlink(missing_ok=True)
    idx_env = {"GIT_INDEX_FILE": str(tmp_index)}
    try:
        if index:
            _git(
                workspace,
                root,
                "update-index",
                "-z",
                "--index-info",
                data=bytes(index),
                extra_env=idx_env,
            )
            tree = _git(workspace, root, "write-tree", extra_env=idx_env).decode().strip()
        else:
            # Standard SHA-1 hash of Git's canonical empty tree.
            tree = _store_git_object(root, "tree", b"").decode("ascii")
    finally:
        tmp_index.unlink(missing_ok=True)
    reference = root / "snapshot.git" / "refs" / "heads" / "checkpoints"
    parent = reference.read_text(encoding="ascii").strip() if reference.exists() else None
    if parent and _git(workspace, root, "rev-parse", f"{parent}^{{tree}}").decode().strip() == tree:
        return parent
    args = ["commit-tree", tree]
    if parent:
        args.extend(["-p", parent])
    commit = _git(workspace, root, *args, data=b"MokioClaw workspace checkpoint\n").decode().strip()
    reference.parent.mkdir(parents=True, exist_ok=True)
    tmp_ref = reference.with_suffix(f".tmp-{os.getpid()}")
    tmp_ref.write_text(commit + "\n", encoding="ascii")
    tmp_ref.replace(reference)
    return commit


def _restore_workspace_git(workspace: Path, root: Path, commit: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{40,64}", commit):
        raise ValueError("Invalid checkpoint Git commit")
    entries = _git(workspace, root, "ls-tree", "-r", "-z", commit).split(b"\0")
    restored = {}
    for entry in filter(None, entries):
        metadata, raw_path = entry.split(b"\t", 1)
        mode, kind, object_id = metadata.decode("ascii").split()
        relative = Path(raw_path.decode("utf-8"))
        target = workspace / relative
        if (relative.is_absolute() or ".." in relative.parts or _excluded(relative.parts)
                or not target.resolve().is_relative_to(workspace)
                or any(_is_link(part)
                       for part in [target, *target.parents] if part.is_relative_to(workspace))):
            raise ValueError(f"Unsafe checkpoint path: {relative}")
        if target.is_file() and target.stat().st_nlink > 1:
            raise ValueError(f"Hard-linked checkpoint target: {relative}")
        if kind != "blob" or mode not in {"100644", "100755"}:
            raise ValueError(f"Unsupported checkpoint file: {relative}")
        restored[relative.as_posix()] = (
            target, _git(workspace, root, "cat-file", "blob", object_id), mode
        )
    # Validate and read all objects before changing any workspace file.
    for item in workspace_manifest(workspace):
        if item["path"] not in restored:
            (workspace / item["path"]).unlink()
    for target, content, mode in restored.values():
        if target.is_dir():
            for directory, _, _ in os.walk(target, topdown=False):
                Path(directory).rmdir()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        if os.name != "nt":
            target.chmod(0o755 if mode == "100755" else 0o644)


def build_recovery_markdown(payload: dict) -> str:
    files = "\n".join(
        f"- `{item['path']}` ({item['size']} bytes)"
        for item in payload.get("workspace_manifest", [])
    ) or "- (empty workspace)"
    return (
        "# MokioClaw recovery\n\n"
        f"Task: {payload.get('task', '')}\n\n"
        f"Status: {payload.get('status', 'running')}\n\n"
        f"Mode: {payload.get('mode', 'light')}\n\n"
        f"Latest node: {payload.get('latest_node') or 'unknown'}\n\n"
        f"Git commit: `{payload.get('git_commit') or 'none'}`\n\n"
        "## Workspace files\n\n" + files + "\n\n"
        "## Resume\n\n```sh\n" + payload["resume_command"] + "\n```\n\n"
        "Resume restores captured workspace files and removes regular files created after "
        "the snapshot. Project Git metadata and checkpoint files are preserved. "
        "The workflow replans from saved context; it does not resume a running process.\n"
    )


class CheckpointManager:
    def __init__(self, runtime, task=""):
        self.workspace = runtime.workspace
        self.mode = normalize_checkpoint_mode(runtime.checkpoint_mode)
        self.root = self.workspace / ".mokioclaw" / "checkpoints"
        self.task = task

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def _validate_root(self) -> None:
        if not self.root.resolve().is_relative_to(self.workspace):
            raise ValueError("Checkpoint directory is outside workspace")
        for path in [self.root, self.root.parent, *self.root.glob("*")]:
            if _is_link(path):
                raise ValueError(f"Unsafe checkpoint metadata path: {path}")

    def save(self, state, *, status="running", latest_node=None, event=None):
        """Save a recoverable state summary, optional full state, and workspace commit."""
        if not self.enabled:
            return None
        self._validate_root()
        self.root.mkdir(parents=True, exist_ok=True)
        serialized = _json_value(
            {key: value for key, value in state.items() if key not in {"runtime", "mcp_tools"}}
        )
        if self.mode == "strict":
            if event is not None:
                with (self.root / "events.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(_json_value(event), ensure_ascii=False) + "\n")
        manifest = workspace_manifest(self.workspace)
        commit = snapshot_workspace_git(self.workspace, self.root, manifest)
        summary = {key: value for key, value in serialized.items()
                   if key not in {"messages", "memory_snapshot"}}
        payload = {
            "schema_version": 1, "mode": self.mode,
            "task": state.get("task", self.task), "status": status,
            "latest_node": latest_node, "saved_at": datetime.now(UTC).isoformat(),
            "workspace": str(self.workspace), "workspace_manifest": manifest,
            "git_commit": commit, "state_summary": summary,
            "resume_command": resume_command(self.workspace),
        }
        # Embed strict state in the atomic checkpoint as well, so interrupted writes to
        # state.json cannot pair new context with an older workspace snapshot.
        if self.mode == "strict":
            payload["state"] = serialized
            _write_json(self.root / "state.json", serialized)
        _write_json(self.root / "checkpoint.json", payload)
        (self.root / "RECOVERY.md").write_text(build_recovery_markdown(payload), encoding="utf-8")
        return {
            "type": "checkpoint_saved", "node": latest_node or "workflow",
            "attempt": state.get("attempts", 0) + 1, "step": None,
            "data": {"path": str(self.root / "checkpoint.json"), "status": status,
                     "mode": self.mode, "git_commit": commit},
        }

    @classmethod
    def load_resume_inputs(cls, runtime, task=None, max_attempts=3):
        """Restore captured files and rebuild workflow inputs using the current runtime."""
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        manager = cls(runtime)
        manager._validate_root()
        path = manager.root / "checkpoint.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1:
            raise ValueError("Unsupported checkpoint schema version")
        saved = payload.get("state", payload.get("state_summary", {}))
        inputs = dict(saved)
        inputs["task"] = payload["task"] if task is None else task
        if not inputs["task"].strip():
            raise ValueError("Task must not be empty")
        inputs["runtime"] = runtime
        inputs["messages"] = messages_from_dict(saved.get("messages", []))
        if not inputs["messages"] and saved:
            inputs["messages"] = [HumanMessage(
                content="Recovered workflow context:\n" + json.dumps(saved, ensure_ascii=False)
            )]
        inputs["attempts"] = saved.get("attempts", 0)
        inputs["max_attempts"] = max(max_attempts, inputs["attempts"] + 1)
        inputs.pop("final_answer", None)
        commit = payload.get("git_commit")
        if commit:
            _restore_workspace_git(manager.workspace, manager.root, commit)
        return inputs, {
            "type": "checkpoint_resumed", "node": payload.get("latest_node") or "workflow",
            "attempt": inputs["attempts"] + 1, "step": None,
            "data": {"path": str(path), "task": inputs["task"], "git_commit": commit},
        }
