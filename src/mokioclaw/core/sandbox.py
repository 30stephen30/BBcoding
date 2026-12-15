"""Pluggable command execution backends (local shell and Docker sandbox)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from langchain_core.tools import ToolException

VALID_SANDBOX_MODES = {"local", "docker"}
DEFAULT_SANDBOX_IMAGE = "python:3.11-slim"
_IMAGE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}$")


def normalize_sandbox_mode(mode: str | None) -> str:
    """Normalize sandbox mode; defaults missing or invalid values to local."""
    normalized = mode.strip().lower() if mode is not None else "local"
    return normalized if normalized in VALID_SANDBOX_MODES else "local"


def validate_docker_image(image: str) -> str:
    """Reject empty or shell-metacharacter image names before invoking Docker."""
    cleaned = (image or "").strip()
    if not cleaned or not _IMAGE_PATTERN.fullmatch(cleaned) or ".." in cleaned:
        raise ToolException(f"Invalid Docker sandbox image name: {image!r}")
    return cleaned


class CommandExecutor(Protocol):
    """Unified execution contract implemented by local and container backends."""

    sandbox_name: str

    def execute(
        self,
        command: str,
        *,
        workspace: Path,
        timeout_seconds: float,
    ) -> dict: ...


@dataclass
class LocalCommandExecutor:
    """Run commands directly in the host shell with cwd=workspace (NOT an OS sandbox)."""

    shell_resolver: Callable[[str], tuple[str, list[str]]]
    popen_factory: Callable[..., subprocess.Popen]
    kill_tree: Callable[[subprocess.Popen], None]
    decode_output: Callable[[bytes | str], str]
    sandbox_name: str = "local"

    def execute(
        self,
        command: str,
        *,
        workspace: Path,
        timeout_seconds: float,
    ) -> dict:
        shell, args = self.shell_resolver(command)
        options = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        try:
            with self.popen_factory(
                args,
                cwd=workspace,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **options,
            ) as process:
                timed_out = False
                try:
                    raw_out, raw_err = process.communicate(timeout=timeout_seconds)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    self.kill_tree(process)
                    raw_out, raw_err = process.communicate(timeout=5)
                except BaseException:
                    self.kill_tree(process)
                    process.wait(timeout=5)
                    raise
                return {
                    "ok": process.returncode == 0 and not timed_out,
                    "shell": shell,
                    "sandbox": self.sandbox_name,
                    "stdout": self.decode_output(raw_out),
                    "stderr": self.decode_output(raw_err),
                    "exit_code": process.returncode,
                    "timed_out": timed_out,
                }
        except (OSError, subprocess.SubprocessError) as exc:
            raise ToolException(f"Cannot execute command: {exc}") from exc


@dataclass
class DockerCommandExecutor:
    """Run commands inside an ephemeral, network-isolated read-only Docker container."""

    image: str = DEFAULT_SANDBOX_IMAGE
    cpus: str = "1"
    memory: str = "512m"
    pids_limit: int = 128
    network: str = "none"
    decode_output: Callable[[bytes | str], str] = lambda data: (
        data if isinstance(data, str) else data.decode("utf-8", errors="replace")
    )
    sandbox_name: str = "docker"

    def build_docker_args(
        self,
        command: str,
        *,
        workspace: Path,
        container_name: str,
        docker_bin: str = "docker",
    ) -> list[str]:
        image = validate_docker_image(self.image)
        resolved_ws = str(Path(workspace).resolve())
        return [
            docker_bin,
            "run",
            "--rm",
            "--name",
            container_name,
            "--network",
            self.network,
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "--cpus",
            str(self.cpus),
            "--memory",
            str(self.memory),
            "--pids-limit",
            str(self.pids_limit),
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "-v",
            f"{resolved_ws}:/workspace:rw",
            "-w",
            "/workspace",
            image,
            "sh",
            "-c",
            command,
        ]

    def _force_remove_container(self, docker_bin: str, container_name: str) -> None:
        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        try:
            subprocess.run(
                [docker_bin, "rm", "-f", container_name],
                capture_output=True,
                timeout=10,
                check=False,
                **kwargs,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    def execute(
        self,
        command: str,
        *,
        workspace: Path,
        timeout_seconds: float,
    ) -> dict:
        validate_docker_image(self.image)
        docker_bin = shutil.which("docker")
        if not docker_bin:
            raise ToolException(
                "Docker CLI is unavailable; install Docker or use --sandbox-mode local."
            )
        container_name = f"mokioclaw-{uuid4().hex[:12]}"
        args = self.build_docker_args(
            command, workspace=workspace, container_name=container_name, docker_bin=docker_bin
        )
        options = (
            {"creationflags": subprocess.CREATE_NO_WINDOW}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        try:
            with subprocess.Popen(
                args,
                cwd=workspace,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **options,
            ) as process:
                timed_out = False
                try:
                    raw_out, raw_err = process.communicate(timeout=timeout_seconds)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    self._force_remove_container(docker_bin, container_name)
                    process.kill()
                    raw_out, raw_err = process.communicate(timeout=5)
                except BaseException:
                    self._force_remove_container(docker_bin, container_name)
                    process.kill()
                    process.wait(timeout=5)
                    raise
                return {
                    "ok": process.returncode == 0 and not timed_out,
                    "shell": "docker:sh",
                    "sandbox": self.sandbox_name,
                    "sandbox_image": self.image,
                    "stdout": self.decode_output(raw_out),
                    "stderr": self.decode_output(raw_err),
                    "exit_code": process.returncode,
                    "timed_out": timed_out,
                }
        except (OSError, subprocess.SubprocessError) as exc:
            raise ToolException(f"Cannot execute Docker sandbox command: {exc}") from exc
