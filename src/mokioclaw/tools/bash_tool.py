import math
import os
import shutil
import signal
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from langchain_core.tools import ToolException

from mokioclaw.core.approval import (
    ApprovalDecision,
    ApprovalRequest,
    classify_command_risk_detail,
    normalize_approval_mode,
)
from mokioclaw.core.sandbox import (
    CommandExecutor,
    DockerCommandExecutor,
    LocalCommandExecutor,
    normalize_sandbox_mode,
)
from mokioclaw.core.state import RuntimeState


def _shell_command(command: str) -> tuple[str, list[str]]:
    bash = shutil.which("bash")
    if os.name == "nt":
        # Prefer native Git Bash over a possible WSL launcher.
        for prefix in (os.getenv("ProgramFiles"), os.getenv("ProgramFiles(x86)")):
            if prefix:
                candidate = Path(prefix) / "Git" / "bin" / "bash.exe"
                if candidate.is_file():
                    bash = str(candidate)
                    break
    if bash:
        return "bash", [bash, "--noprofile", "--norc", "-c", command]
    if os.name == "nt":
        powershell = shutil.which("pwsh") or shutil.which("powershell")
        if powershell:
            return "powershell", [
                powershell,
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                command,
            ]
    raise ToolException("Bash is unavailable. Install Bash (Git Bash on Windows).")


def _decode_output(data: bytes | str) -> str:
    """Decode subprocess stdout/stderr: UTF-8 first, GBK fallback on Windows.

    Windows consoles (cmd/PowerShell with cp936 code page) emit non-ASCII text
    as GBK bytes; decoding strictly as UTF-8 corrupts it into replacement chars
    (which then breaks downstream JSON parsing). Prefer UTF-8, then the local
    ANSI code page, and only as a last resort replace-lenient UTF-8.
    Accepts str as-is (e.g. mocked subprocess in tests) for call-site safety.
    """
    if isinstance(data, str):
        return data
    if not data:
        return ""
    for encoding in ("utf-8", "cp936", "latin-1"):
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def _kill_process_tree(process: subprocess.Popen) -> None:
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                timeout=5,
                creationflags=subprocess.CREATE_NO_WINDOW,
                check=False,
            )
        finally:
            # Even if taskkill fails, never leave Popen.__exit__ waiting indefinitely.
            if process.poll() is None:
                process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@dataclass
class BashTool:
    state: RuntimeState
    approval_mode: str | None = None
    approval_handler: Callable[[ApprovalRequest], ApprovalDecision] | None = None
    executor: CommandExecutor | None = None

    def __post_init__(self) -> None:
        if self.approval_mode is None:
            self.approval_mode = self.state.approval_mode
        if self.approval_handler is None:
            self.approval_handler = self.state.approval_handler

    def _resolve_executor(self) -> CommandExecutor:
        if self.executor is not None:
            return self.executor
        if normalize_sandbox_mode(self.state.sandbox_mode) == "docker":
            return DockerCommandExecutor(
                image=self.state.sandbox_image,
                decode_output=_decode_output,
            )
        return LocalCommandExecutor(
            shell_resolver=lambda cmd: _shell_command(cmd),
            popen_factory=lambda *a, **kw: subprocess.Popen(*a, **kw),
            kill_tree=_kill_process_tree,
            decode_output=_decode_output,
        )

    def run(self, command: str, timeout_seconds: float = 30) -> dict:
        """Run a workspace shell command after checking command risk and approval."""
        return self.run_bash(command, timeout_seconds)

    def run_bash(self, command: str, timeout_seconds: float = 30) -> dict:
        """Run a shell command with workspace cwd and timeout via the configured executor."""
        if not command.strip():
            raise ToolException("command must not be empty")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ToolException("timeout_seconds must be a finite number > 0")
        risk = classify_command_risk_detail(command)
        approval_metadata: dict = {"requires_approval": risk is not None}
        if risk is not None:
            risk_level, risk_reason = risk
            request = ApprovalRequest(
                id=f"approval-{uuid4().hex[:8]}",
                command=command,
                risk_reason=risk_reason,
                risk_level=risk_level,
            )
            mode = normalize_approval_mode(self.approval_mode)
            if mode == "auto":
                decision = ApprovalDecision(True, "Automatically approved")
            elif mode == "deny":
                decision = ApprovalDecision(False, "Risky commands are denied by approval mode")
            elif self.approval_handler is None:
                decision = ApprovalDecision(False, "Inline approval requires an approval_handler")
            else:
                decision = self.approval_handler(request)
                if not isinstance(decision, ApprovalDecision):
                    raise ToolException("approval_handler must return an ApprovalDecision")
            approval_metadata.update(
                approval_id=request.id,
                risk_level=risk_level,
                risk_reason=risk_reason,
                approved=decision.approved,
                approval_reason=decision.reason,
            )
            if not decision.approved:
                return {
                    "ok": False,
                    "shell": None,
                    "sandbox": normalize_sandbox_mode(self.state.sandbox_mode),
                    "stdout": "",
                    "stderr": decision.reason or "Command approval denied",
                    "exit_code": None,
                    "timed_out": False,
                    **approval_metadata,
                }
        outcome = self._resolve_executor().execute(
            command,
            workspace=self.state.workspace,
            timeout_seconds=timeout_seconds,
        )
        return {**outcome, **approval_metadata}
