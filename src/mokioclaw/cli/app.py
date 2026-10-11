from contextlib import nullcontext
from pathlib import Path
from typing import Annotated

import typer

from mokioclaw.core.agent import run_agent
from mokioclaw.core.state import RuntimeState
from mokioclaw.graph.context import DEFAULT_CONTEXT_TOKEN_LIMIT

from .tracing import ConsoleTrace, default_log_path

app = typer.Typer(help="MokioClaw: execute a task using workspace tools.", no_args_is_help=True)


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
        for event in run_agent(
            task,
            state,
            max_attempts=max_attempts,
            max_loops=max_steps,
            context_token_limit=context_token_limit,
        ):
            observer.emit_event(event)
            if event["type"] == "node_update" and event["node"] == "final":
                final_answer = event["data"]["final_answer"]
        token_summary = observer.token_summary()
        if token_summary:
            if stream is not None:
                typer.echo(token_summary, file=stream, err=True)
                stream.flush()
            typer.echo(token_summary, err=True)
    return final_answer


@app.command()
def main(
    task: Annotated[str, typer.Argument(help="Task to complete (quote tasks containing spaces).")],
    workspace: Annotated[
        Path | None,
        typer.Option("--workspace", "-w", help="Workspace path; defaults to ./workspace."),
    ] = None,
    max_steps: Annotated[
        int, typer.Option(min=1, help="Maximum model turns per planner/codeAgent/verifier run.")
    ] = 10,
    max_attempts: Annotated[int, typer.Option(min=1, help="Maximum verification attempts.")] = 3,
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
) -> None:
    if not task.strip():
        raise typer.BadParameter("Task must not be empty.", param_hint="task")
    log_path = (log_file or default_log_path()).expanduser().resolve() if trace else None
    try:
        state = RuntimeState(workspace=workspace or Path.cwd() / "workspace")
        result = run_task(
            task,
            state,
            max_steps=max_steps,
            max_attempts=max_attempts,
            trace=trace,
            trace_limit=trace_limit,
            log_file=log_path,
            context_token_limit=context_token_limit,
        )
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    finally:
        if log_path is not None and log_path.is_file():
            typer.echo(f"日志已保存：{log_path}", err=True)
    typer.echo(result)
