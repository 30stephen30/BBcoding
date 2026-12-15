from contextlib import nullcontext
from pathlib import Path
from typing import Annotated, Literal

import typer

from mokioclaw.core.agent import run_agent
from mokioclaw.core.approval import ApprovalDecision, ApprovalRequest
from mokioclaw.core.sandbox import DEFAULT_SANDBOX_IMAGE
from mokioclaw.core.state import RuntimeState
from mokioclaw.graph.context import DEFAULT_CONTEXT_TOKEN_LIMIT

from .tracing import ConsoleTrace, default_log_path

app = typer.Typer(help="MokioClaw: execute a task using workspace tools.", no_args_is_help=True)


def _request_approval(request: ApprovalRequest) -> ApprovalDecision:
    """Show the risky command and obtain an explicit terminal decision."""
    typer.echo(f"Approval {request.id}: {request.risk_reason}", err=True)
    typer.echo(request.command, err=True)
    try:
        approved = typer.confirm("Approve this command?", default=False, err=True)
    except typer.Abort:
        return ApprovalDecision(False, "Approval declined or input unavailable")
    return ApprovalDecision(approved, "Approved by user" if approved else "Denied by user")


def run_task(
    task: str,
    state: RuntimeState,
    max_steps: int = 10,
    *,
    max_attempts: int = 3,
    trace: bool = True,
    trace_limit: int = 0,
    log_file: Path | None = None,
    context_token_limit: int = DEFAULT_CONTEXT_TOKEN_LIMIT,
    resume: bool = False,
) -> str:
    """Save workflow events to a log file and return the formatted final answer."""
    if trace_limit < 0:
        raise ValueError("trace_limit must be >= 0")
    log_path = (log_file or default_log_path()).expanduser().resolve() if trace else None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    final_answer = ""
    with (
        log_path.open("a", encoding="utf-8", newline="\n", buffering=1)
        if log_path is not None
        else nullcontext()
    ) as stream:
        observer = ConsoleTrace(enabled=trace, char_limit=trace_limit, stream=stream)
        resume_options = {"resume": True} if resume else {}
        for event in run_agent(
            task,
            state,
            max_attempts=max_attempts,
            max_loops=max_steps,
            context_token_limit=context_token_limit,
            **resume_options,
        ):
            observer.emit_event(event)
            if event["type"] == "node_update" and event["node"] == "final":
                final_answer = event["data"]["final_answer"]
        token_summary = observer.token_summary()
        if trace and token_summary and stream is not None:
            typer.echo(token_summary, file=stream)
            stream.flush()
    return final_answer


@app.command()
def main(
    ctx: typer.Context,
    task: Annotated[
        str, typer.Argument(help="Task to complete (quote tasks containing spaces).")
    ] = "",
    workspace: Annotated[
        Path | None,
        typer.Option("--workspace", "-w", help="Workspace path; defaults to ./workspace."),
    ] = None,
    max_steps: Annotated[
        int, typer.Option(min=1, help="Maximum model turns per planner/codeAgent/verifier run.")
    ] = 10,
    max_attempts: Annotated[
        int, typer.Option("--max-attempts", min=1, help="Maximum verification attempts.")
    ] = 3,
    approval_mode: Annotated[
        Literal["inline", "auto", "deny"],
        typer.Option("--approval-mode", help="Approval policy for risky shell commands."),
    ] = "inline",
    context_token_limit: Annotated[
        int, typer.Option(min=1, help="Context token budget; reserves 20% for output and tools.")
    ] = DEFAULT_CONTEXT_TOKEN_LIMIT,
    trace: Annotated[
        bool,
        typer.Option("--trace/--no-trace", help="Save workflow events to a log file."),
    ] = True,
    trace_limit: Annotated[
        int,
        typer.Option(min=0, help="Characters per log event; 0 keeps full contents."),
    ] = 0,
    log_file: Annotated[
        Path | None,
        typer.Option("--log-file", help="Log path; defaults to a unique file in ./logs/."),
    ] = None,
    resume: Annotated[
        Path | None, typer.Option("--resume", help="Restore a checkpoint from this workspace.")
    ] = None,
    checkpoint_mode: Annotated[
        Literal["light", "strict", "off"],
        typer.Option("--checkpoint-mode", help="Checkpoint mode: light, strict, or off."),
    ] = "light",
    trace_mode: Annotated[
        Literal["on", "off"],
        typer.Option("--trace-mode", help="Structured trace mode: on or off."),
    ] = "on",
    trace_id: Annotated[
        str | None, typer.Option("--trace-id", help="Optional unique ID for this execution trace.")
    ] = None,
    sandbox_mode: Annotated[
        Literal["local", "docker"],
        typer.Option("--sandbox-mode", help="Command execution backend: local or docker."),
    ] = "local",
    sandbox_image: Annotated[
        str,
        typer.Option("--sandbox-image", help="Docker image used when --sandbox-mode docker."),
    ] = DEFAULT_SANDBOX_IMAGE,
    mcp_config: Annotated[
        Path | None,
        typer.Option("--mcp-config", help="Path to MCP servers JSON config file."),
    ] = None,
) -> None:
    if not task.strip() and resume is None:
        raise typer.BadParameter("Task must not be empty.", param_hint="task")
    if resume is not None and workspace is not None and resume.resolve() != workspace.resolve():
        raise typer.BadParameter("--resume and --workspace must refer to the same workspace.")
    log_path = (log_file or default_log_path()).expanduser().resolve() if trace else None
    effective_trace_mode = trace_mode
    trace_mode_source = ctx.get_parameter_source("trace_mode")
    if not trace and trace_mode_source is not None and trace_mode_source.name == "DEFAULT":
        effective_trace_mode = "off"
    try:
        state = RuntimeState(
            workspace=resume or workspace or Path.cwd() / "workspace",
            checkpoint_mode=checkpoint_mode,
            trace_mode=effective_trace_mode,
            trace_id=trace_id,
            approval_mode=approval_mode,
            approval_handler=_request_approval if approval_mode == "inline" else None,
            resume_from=resume.expanduser().resolve() if resume is not None else None,
            sandbox_mode=sandbox_mode,
            sandbox_image=sandbox_image,
            mcp_config=mcp_config,
        )
        resume_options = {"resume": True} if resume is not None else {}
        result = run_task(
            task,
            state,
            max_steps=max_steps,
            max_attempts=max_attempts,
            trace=trace,
            trace_limit=trace_limit,
            log_file=log_path,
            context_token_limit=context_token_limit,
            **resume_options,
        )
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    finally:
        if log_path is not None and log_path.is_file():
            typer.echo(f"日志已保存：{log_path}", err=True)
    typer.echo(result)
