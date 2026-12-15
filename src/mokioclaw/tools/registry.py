from collections.abc import Callable

from langchain_core.tools import StructuredTool

from mokioclaw.core.approval import ApprovalDecision, ApprovalRequest
from mokioclaw.core.state import RuntimeState

from .bash_tool import BashTool
from .file_tools import FileEditTool, FileReadTool, FileWriteTool
from .glob_tool import GlobTool
from .grep_tool import GrepTool
from .notepad_tools import NotepadReadTool


def build_tools(
    state: RuntimeState,
    *,
    approval_mode: str | None = None,
    approval_handler: Callable[[ApprovalRequest], ApprovalDecision] | None = None,
    include_glob: bool = False,
) -> list[StructuredTool]:
    """Bind shared runtime state without exposing it in model-facing input schemas."""
    implementations: list = [
        FileReadTool(state),
        FileWriteTool(state),
        FileEditTool(state),
        GrepTool(state),
        BashTool(state, approval_mode=approval_mode, approval_handler=approval_handler),
    ]
    if include_glob:
        implementations.append(GlobTool(state))

    return _bind_tools(implementations)


def build_read_only_tools(state: RuntimeState) -> list[StructuredTool]:
    """Expose workspace inspection without file mutations or arbitrary shell access."""
    return _bind_tools([FileReadTool(state), GrepTool(state)])


def build_verifier_tools(state: RuntimeState) -> list[StructuredTool]:
    """Expose read-only workspace inspection plus glob discovery and durable notepad reading."""
    return _bind_tools(
        [FileReadTool(state), GrepTool(state), GlobTool(state), NotepadReadTool(state)]
    )


def _bind_tools(implementations: list) -> list[StructuredTool]:
    return [
        StructuredTool.from_function(
            func=implementation.run,
            name=type(implementation).__name__,
            handle_tool_error=True,
            handle_validation_error="Invalid tool arguments. Check the tool schema and retry.",
        )
        for implementation in implementations
    ]
