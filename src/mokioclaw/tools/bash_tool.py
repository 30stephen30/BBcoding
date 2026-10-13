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
    classify_command_risk,
    normalize_approval_mode,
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

    def __post_init__(self) -> None:
        if self.approval_mode is None:
            self.approval_mode = self.state.approval_mode
        if self.approval_handler is None:
            self.approval_handler = self.state.approval_handler

    def run(self, command: str, timeout_seconds: float = 30) -> dict:
        """Run a workspace shell command after checking command risk and approval."""
        return self.run_bash(command, timeout_seconds)

    def run_bash(self, command: str, timeout_seconds: float = 30) -> dict:
        """Run a shell command with workspace cwd and a timeout, NOT an OS sandbox.

        Prefer Bash; on Windows without Bash use PowerShell. Return shell, stdout,
        stderr, exit_code and timed_out. Commands must stay inside workspace.
        """
        if not command.strip():
            raise ToolException("command must not be empty")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ToolException("timeout_seconds must be a finite number > 0")
        risk_reason = classify_command_risk(command)
        approval_metadata = {"requires_approval": risk_reason is not None}
        if risk_reason is not None:
            request = ApprovalRequest(
                id=f"approval-{uuid4().hex[:8]}", command=command, risk_reason=risk_reason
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
                risk_reason=risk_reason,
                approved=decision.approved,
                approval_reason=decision.reason,
            )
            if not decision.approved:
                return {
                    "ok": False,
                    "shell": None,
                    "stdout": "",
                    "stderr": decision.reason or "Command approval denied",
                    "exit_code": None,
                    "timed_out": False,
                    **approval_metadata,
                }
        shell, args = _shell_command(command)
        options = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        try:
            with subprocess.Popen(
                args,
                cwd=self.state.workspace,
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
                    _kill_process_tree(process)
                    raw_out, raw_err = process.communicate(timeout=5)
                except BaseException:
                    _kill_process_tree(process)
                    process.wait(timeout=5)
                    raise
                stdout = _decode_output(raw_out)
                stderr = _decode_output(raw_err)
                return {
                    "ok": process.returncode == 0 and not timed_out,
                    "shell": shell,
                    "stdout": stdout,
                    "stderr": stderr,
                    "exit_code": process.returncode,
                    "timed_out": timed_out,
                    **approval_metadata,
                }
        except (OSError, subprocess.SubprocessError) as exc:
            raise ToolException(f"Cannot execute command: {exc}") from exc
