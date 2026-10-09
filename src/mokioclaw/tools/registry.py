from langchain_core.tools import StructuredTool

from mokioclaw.core.state import RuntimeState

from .bash_tool import BashTool
from .file_tools import FileEditTool, FileReadTool, FileWriteTool
from .grep_tool import GrepTool


def build_tools(state: RuntimeState) -> list[StructuredTool]:
    """Bind shared runtime state without exposing it in model-facing input schemas."""
    implementations = [
        FileReadTool(state),
        FileWriteTool(state),
        FileEditTool(state),
        GrepTool(state),
        BashTool(state),
    ]

    return _bind_tools(implementations)


def build_read_only_tools(state: RuntimeState) -> list[StructuredTool]:
    """Expose workspace inspection without file mutations or arbitrary shell access."""
    return _bind_tools([FileReadTool(state), GrepTool(state)])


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
