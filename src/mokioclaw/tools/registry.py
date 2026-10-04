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
    return [
        StructuredTool.from_function(
            func=implementation.run,
            name=type(implementation).__name__,
            handle_tool_error=True,
            handle_validation_error="Invalid tool arguments. Check the tool schema and retry.",
        )
        for implementation in implementations
    ]
