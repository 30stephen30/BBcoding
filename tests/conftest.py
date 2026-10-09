import json
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

from mokioclaw.core import RuntimeState


@pytest.fixture(autouse=True)
def isolated_provider_environment(monkeypatch):
    # Do not use real credentials, and restore dotenv's direct environment writes.
    for name in [
        "MOKIOCLAW_PROVIDER",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_MODEL",
        "DEEPSEEK_BASE_URL",
        "DEEPSEEK_THINKING",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_BASE_URL",
        "ZHIPU_API_KEY",
        "ZHIPU_MODEL",
        "ZHIPU_BASE_URL",
        "ZHIPU_THINKING",
    ]:
        monkeypatch.setenv(name, "temporary-test-value")
        monkeypatch.delenv(name)


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return RuntimeState(tmp_path / "workspace")


@pytest.fixture
def token_counter():
    model = Mock(spec=["get_num_tokens_from_messages"])
    model.get_num_tokens_from_messages.return_value = 100
    return model


@pytest.fixture
def mock_workflow(monkeypatch, token_counter):
    """Use the real supervisor and specialists around a test-specific code model."""
    from mokioclaw.agents import code_agent
    from mokioclaw.graph import nodes

    class StageModel:
        def __init__(self, payload, *, supervisor=False):
            self.payload = payload
            self.supervisor = supervisor
            self.called = False

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            if self.supervisor and not self.called:
                self.called = True
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "TodoWriteTool",
                            "args": self.payload,
                            "id": "plan",
                            "type": "tool_call",
                        },
                        {
                            "name": "CallCodeAgentTool",
                            "args": {"instruction": "Complete the task"},
                            "id": "delegate",
                            "type": "tool_call",
                        },
                    ],
                )
            if self.supervisor:
                return AIMessage(content="Specialist work delegated")
            return AIMessage(content=json.dumps(self.payload))

    def install(actor, *, passed=True):
        plan = {
            "plan_summary": "Complete the task",
            "todos": [
                {"id": "todo-1", "content": "Complete the task", "status": "pending", "note": ""}
            ],
            "acceptance_criteria": ["Task completed"],
            "verification_commands": [],
        }
        report = {
            "passed": passed,
            "reason": "Verified" if passed else "Task incomplete",
            "checks": [{"name": "Task", "passed": passed, "detail": "Reviewed test output"}],
            "recommended_next_instruction": "" if passed else "Fix remaining work",
        }
        stage = 0

        def factory():
            nonlocal stage
            stage += 1
            return [
                StageModel(plan, supervisor=True),
                token_counter,
                StageModel(report),
                token_counter,
            ][(stage - 1) % 4]

        monkeypatch.setattr(nodes, "create_model", factory)
        monkeypatch.setattr(code_agent, "create_model", lambda: actor)

    return install
