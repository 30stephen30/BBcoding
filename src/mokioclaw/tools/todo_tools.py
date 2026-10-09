from dataclasses import dataclass
from typing import Literal

from langchain_core.tools import ToolException
from pydantic import BaseModel, Field, model_validator

from mokioclaw.graph.state import TodoItem

TodoStatus = Literal["pending", "in_progress", "completed", "blocked"]


class TodoSpec(BaseModel):
    id: str = Field(min_length=1)
    content: str = Field(min_length=1)
    status: TodoStatus
    note: str


class TodoWriteTool(BaseModel):
    """Submit the complete task plan with todos and concrete acceptance checks."""

    plan_summary: str = Field(min_length=1)
    todos: list[TodoSpec] = Field(min_length=1)
    acceptance_criteria: list[str]
    verification_commands: list[str]

    @model_validator(mode="after")
    def unique_ids(self):
        ids = [todo.id for todo in self.todos]
        if len(ids) != len(set(ids)):
            raise ValueError("Todo IDs must be unique")
        return self


@dataclass
class TodoUpdateTool:
    todos: list[TodoItem]

    def run(self, id: str, status: TodoStatus, note: str | None = None) -> dict:
        """Update one todo by ID; provide a note describing progress or a blocker."""
        for todo in self.todos:
            if todo["id"] == id:
                todo["status"] = status
                if note is not None:
                    todo["note"] = note
                return dict(todo)
        raise ToolException(f"Unknown todo ID: {id}")
