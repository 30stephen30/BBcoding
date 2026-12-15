import json

import httpx
import pytest

from mokioclaw import providers
from mokioclaw.cli.app import run_task
from mokioclaw.cli.tracing import _redact
from mokioclaw.providers import config, zhipu_provider


def test_zhipu_default_configuration_uses_independent_credentials(monkeypatch):
    monkeypatch.setattr(config, "find_dotenv", lambda **kwargs: "")
    monkeypatch.setenv("MOKIOCLAW_PROVIDER", "zhipu")
    monkeypatch.setenv("ZHIPU_API_KEY", "test-zhipu-key")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")
    monkeypatch.setenv("OPENAI_MODEL", "unrelated-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.example/v1")
    monkeypatch.setattr(zhipu_provider, "ZhipuChatModel", lambda **kwargs: kwargs)
    model = providers.create_model()
    assert model["api_key"] == "test-zhipu-key"
    assert model["model"] == "glm-4.7-flash"
    assert model["base_url"] == "https://open.bigmodel.cn/api/paas/v4/"
    assert model["extra_body"] == {"thinking": {"type": "disabled"}}
    assert model["use_responses_api"] is False
    assert model["timeout"] == 120


def test_zhipu_dotenv_and_environment_precedence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "MOKIOCLAW_PROVIDER=zhipu\nZHIPU_API_KEY=test-dotenv-key\n"
        "ZHIPU_MODEL=glm-4.7-flash\nZHIPU_BASE_URL=https://example.org/api/paas/v4/\n"
        "ZHIPU_THINKING=enabled\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ZHIPU_API_KEY", "test-environment-key")
    monkeypatch.setattr(zhipu_provider, "ZhipuChatModel", lambda **kwargs: kwargs)
    model = providers.create_model()
    assert model["api_key"] == "test-environment-key"
    assert model["model"] == "glm-4.7-flash"
    assert model["base_url"] == "https://example.org/api/paas/v4/"
    assert model["extra_body"] == {"thinking": {"type": "enabled"}}
    monkeypatch.setenv("ZHIPU_MODEL", "custom-glm")
    monkeypatch.setenv("ZHIPU_BASE_URL", "https://custom.example/v4/")
    monkeypatch.setenv("ZHIPU_THINKING", "disabled")
    model = providers.create_model()
    assert model["model"] == "custom-glm"
    assert model["base_url"] == "https://custom.example/v4/"
    assert model["extra_body"] == {"thinking": {"type": "disabled"}}


@pytest.mark.parametrize("key", ["", " ", "your-zhipu-api-key"])
def test_zhipu_rejects_missing_or_placeholder_key(monkeypatch, key):
    monkeypatch.setattr(config, "find_dotenv", lambda **kwargs: "")
    monkeypatch.setenv("MOKIOCLAW_PROVIDER", "zhipu")
    monkeypatch.setenv("ZHIPU_API_KEY", key)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-key")
    with pytest.raises(ValueError, match="ZHIPU_API_KEY"):
        providers.create_model()


def test_zhipu_rejects_invalid_thinking_mode(monkeypatch):
    monkeypatch.setattr(config, "find_dotenv", lambda **kwargs: "")
    monkeypatch.setenv("ZHIPU_API_KEY", "test-key")
    monkeypatch.setenv("ZHIPU_THINKING", "invalid")
    with pytest.raises(ValueError, match="ZHIPU_THINKING"):
        zhipu_provider.create_model()


def test_zhipu_blank_model_and_url_use_defaults(monkeypatch):
    monkeypatch.setattr(config, "find_dotenv", lambda **kwargs: "")
    monkeypatch.setenv("ZHIPU_API_KEY", "test-key")
    monkeypatch.setenv("ZHIPU_MODEL", " ")
    monkeypatch.setenv("ZHIPU_BASE_URL", " ")
    monkeypatch.setattr(zhipu_provider, "ZhipuChatModel", lambda **kwargs: kwargs)
    model = zhipu_provider.create_model()
    assert model["model"] == "glm-4.7-flash"
    assert model["base_url"] == "https://open.bigmodel.cn/api/paas/v4/"


def tool_call(name, args, id):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.mark.parametrize("thinking", ["disabled", "enabled"])
def test_zhipu_real_sdk_supervisor_tool_cycle_without_network(state, monkeypatch, thinking):
    """Exercise real API serialization, nested code delegation and verifier output."""
    from mokioclaw.agents import code_agent
    from mokioclaw.graph import nodes

    monkeypatch.setattr(config, "find_dotenv", lambda **kwargs: "")
    monkeypatch.setenv("MOKIOCLAW_PROVIDER", "zhipu")
    monkeypatch.setenv("ZHIPU_API_KEY", "test-zhipu-key")
    monkeypatch.setenv("ZHIPU_THINKING", thinking)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.example/v1")
    requests = []
    plan = {
        "plan_summary": "Create greeting",
        "todos": [{"id": "write", "content": "Write hello.txt", "status": "pending", "note": ""}],
        "acceptance_criteria": ["hello.txt contains 你好"],
        "verification_commands": [],
    }

    def handle(request):
        assert request.url.host == "open.bigmodel.cn"
        assert request.url.path == "/api/paas/v4/chat/completions"
        assert request.headers["authorization"] == "Bearer test-zhipu-key"
        payload = json.loads(request.content)
        assert payload["model"] == "glm-4.7-flash"
        assert payload["thinking"] == {"type": thinking}
        names = {tool["function"]["name"] for tool in payload["tools"]}
        requests.append(payload)
        step = len(requests)
        if step == 1:
            assert names == {"TodoWriteTool", "CallSearchAgentTool", "CallCodeAgentTool"}
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    tool_call("TodoWriteTool", plan, "plan"),
                    tool_call("CallCodeAgentTool", {"instruction": "Write hello.txt"}, "code"),
                ],
            }
        elif step == 2:
            assert {"FileWriteTool", "TodoUpdateTool", "NotepadReadTool"} <= names
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    tool_call("TodoUpdateTool", {"id": "write", "status": "in_progress"}, "start"),
                    tool_call(
                        "FileWriteTool", {"file_path": "hello.txt", "content": "你好"}, "write"
                    ),
                    tool_call("TodoUpdateTool", {"id": "write", "status": "completed"}, "finish"),
                ],
            }
        elif step in {3, 4}:
            assert payload["messages"][-1]["role"] == "tool"
            assert payload["messages"][-1]["tool_call_id"] == ("finish" if step == 3 else "code")
            assistant = next(m for m in payload["messages"] if m["role"] == "assistant")
            if thinking == "enabled":
                assert assistant["reasoning_content"] == (
                    "reasoning-2" if step == 3 else "reasoning-1"
                )
            else:
                assert "reasoning_content" not in assistant
            message = {
                "role": "assistant",
                "content": "文件已创建" if step == 3 else "Implementation delegated",
            }
        else:
            assert step == 5
            assert names == {"FileReadTool", "GrepTool", "GlobTool", "NotepadReadTool"}
            message = {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "passed": True,
                        "reason": "Greeting verified",
                        "checks": [{"name": "Greeting", "passed": True, "detail": "File created"}],
                        "recommended_next_instruction": "",
                    }
                ),
            }
        if thinking == "enabled":
            message["reasoning_content"] = f"reasoning-{step}"
        return httpx.Response(
            200,
            json={
                "id": f"response-{step}",
                "object": "chat.completion",
                "created": 1,
                "model": "glm-4.7-flash",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    real_class = zhipu_provider.ZhipuChatModel
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        monkeypatch.setattr(
            zhipu_provider,
            "ZhipuChatModel",
            lambda **kwargs: real_class(http_client=client, **{**kwargs, "max_retries": 0}),
        )
        monkeypatch.setattr(nodes, "create_model", providers.create_model)
        monkeypatch.setattr(code_agent, "create_model", providers.create_model)
        answer = run_task("Create greeting", state)
    assert "Status: PASSED" in answer
    assert "文件已创建" in answer
    assert len(requests) == 5
    assert (state.workspace / "hello.txt").read_text(encoding="utf-8") == "你好"
    log = next((state.workspace.parent / "logs").glob("*.log")).read_text(encoding="utf-8")
    assert "reasoning-1" not in log
    assert "reasoning-2" not in log
    assert "test-zhipu-key" not in log


def test_zhipu_reasoning_response_dict_keeps_usage_and_tool_calls():
    model = zhipu_provider.ZhipuChatModel(api_key="test-key", model="glm-4.7-flash")
    result = model._create_chat_result(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "private reasoning",
                        "tool_calls": [tool_call("FileReadTool", {"file_path": "a.txt"}, "read")],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        }
    )
    message = result.generations[0].message
    assert message.additional_kwargs["reasoning_content"] == "private reasoning"
    assert message.tool_calls[0]["id"] == "read"
    assert message.usage_metadata["total_tokens"] == 7


def test_zhipu_and_tavily_keys_are_redacted_in_logs(monkeypatch):
    monkeypatch.setenv("ZHIPU_API_KEY", "test-zhipu-key")
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    original = {
        "ZHIPU_API_KEY": "key",
        "TAVILY_API_KEY": "key",
        "content": "test-zhipu-key test-tavily-key",
    }
    assert _redact(original) == {
        "ZHIPU_API_KEY": "[REDACTED]",
        "TAVILY_API_KEY": "[REDACTED]",
        "content": "[REDACTED] [REDACTED]",
    }
    assert original["content"] == "test-zhipu-key test-tavily-key"
