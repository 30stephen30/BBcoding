import math
import os
import shutil
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path

from langchain_core.tools import ToolException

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

    def run(self, command: str, timeout_seconds: float = 30) -> dict:
        """Run a shell command with workspace cwd and a timeout, NOT an OS sandbox.

        Prefer Bash; on Windows without Bash use PowerShell. Return shell, stdout,
        stderr, exit_code and timed_out. Commands must stay inside workspace.
        """
        if not command.strip():
            raise ToolException("command must not be empty")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ToolException("timeout_seconds must be a finite number > 0")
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
                encoding="utf-8",
                errors="replace",
                **options,
            ) as process:
                timed_out = False
                try:
                    stdout, stderr = process.communicate(timeout=timeout_seconds)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    _kill_process_tree(process)
                    stdout, stderr = process.communicate(timeout=5)
                except BaseException:
                    _kill_process_tree(process)
                    process.wait(timeout=5)
                    raise
                return {
                    "shell": shell,
                    "stdout": stdout,
                    "stderr": stderr,
                    "exit_code": process.returncode,
                    "timed_out": timed_out,
                }
        except (OSError, subprocess.SubprocessError) as exc:
            raise ToolException(f"Cannot execute command: {exc}") from exc
