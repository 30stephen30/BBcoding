import json

import httpx
import pytest

from mokioclaw import providers
from mokioclaw.cli.app import run_task
from mokioclaw.providers import config, deepseek_provider


def test_default_provider_does_not_need_openai_key(monkeypatch):
    monkeypatch.setattr(config, "find_dotenv", lambda **kwargs: "")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-deepseek-key")
    monkeypatch.setattr(deepseek_provider, "DeepSeekChatModel", lambda **kwargs: kwargs)
    model = providers.create_model()
    assert model["api_key"] == "test-deepseek-key"
    assert model["model"] == "deepseek-flash"
    assert model["api_base"] == "https://api.deepseek.com"
    assert model["extra_body"] == {"thinking": {"type": "disabled"}}


def test_provider_is_selected_from_dotenv_with_environment_precedence(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "MOKIOCLAW_PROVIDER=deepseek\nDEEPSEEK_API_KEY=test-dotenv-key\n"
        "DEEPSEEK_MODEL=custom-deepseek\nDEEPSEEK_BASE_URL=https://example.com/v1\n"
        "DEEPSEEK_THINKING=enabled\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(deepseek_provider, "DeepSeekChatModel", lambda **kwargs: kwargs)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-env-key")
    model = providers.create_model()
    assert model["api_key"] == "test-env-key"
    assert model["model"] == "custom-deepseek"
    assert model["api_base"] == "https://example.com/v1"
    assert model["extra_body"] == {"thinking": {"type": "enabled"}}
    monkeypatch.setenv("MOKIOCLAW_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setattr(providers.openai_provider, "ChatOpenAI", lambda **kwargs: kwargs)
    openai_model = providers.create_model()
    assert openai_model["api_key"] == "test-openai-key"
    assert openai_model["model"] == "gpt-4o-mini"
    assert openai_model["base_url"] is None


@pytest.mark.parametrize("key", ["", " ", "your-deepseek-api-key"])
def test_deepseek_rejects_missing_or_placeholder_key(monkeypatch, key):
    monkeypatch.setattr(config, "find_dotenv", lambda **kwargs: "")
    monkeypatch.setenv("DEEPSEEK_API_KEY", key)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        providers.create_model()


def test_invalid_provider_and_thinking_mode(monkeypatch):
    monkeypatch.setattr(config, "find_dotenv", lambda **kwargs: "")
    monkeypatch.setenv("MOKIOCLAW_PROVIDER", "unknown")
    with pytest.raises(ValueError, match="MOKIOCLAW_PROVIDER"):
        providers.create_model()
    monkeypatch.setenv("MOKIOCLAW_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_THINKING", "invalid")
    with pytest.raises(ValueError, match="DEEPSEEK_THINKING"):
        providers.create_model()


@pytest.mark.parametrize("thinking", ["enabled", "disabled"])
def test_real_adapter_http_tool_cycle_without_network(state, monkeypatch, thinking):
    """Exercise actual SDK request/response conversion with an in-memory HTTP transport."""
    from mokioclaw.agents import code_agent
    from mokioclaw.graph import nodes

    monkeypatch.setattr(config, "find_dotenv", lambda **kwargs: "")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-deepseek-key")
    monkeypatch.setenv("DEEPSEEK_THINKING", thinking)
    # An unrelated OpenAI credential/endpoint must never be used by DeepSeek.
    monkeypatch.setenv("OPENAI_API_KEY", "test-unrelated-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.example/v1")
    requests = []

    def handle(request):
        assert request.url.host == "api.deepseek.com"
        assert request.url.path == "/chat/completions"
        assert request.headers["authorization"] == "Bearer test-deepseek-key"
        payload = json.loads(request.content)
        assert payload["thinking"] == {"type": thinking}
        tool_names = {tool["function"]["name"] for tool in payload["tools"]}
        requests.append(payload)
        if len(requests) == 1:
            assert tool_names == {"TodoWriteTool", "CallSearchAgentTool", "CallCodeAgentTool"}
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "plan-1",
                        "type": "function",
                        "function": {
                            "name": "TodoWriteTool",
                            "arguments": json.dumps(
                                {
                                    "plan_summary": "Create greeting",
                                    "todos": [
                                        {
                                            "id": "write",
                                            "content": "Write hello.txt",
                                            "status": "pending",
                                            "note": "",
                                        }
                                    ],
                                    "acceptance_criteria": ["File contains the greeting"],
                                    "verification_commands": [],
                                }
                            ),
                        },
                    },
                    {
                        "id": "code-1",
                        "type": "function",
                        "function": {
                            "name": "CallCodeAgentTool",
                            "arguments": json.dumps({"instruction": "Create hello.txt"}),
                        },
                    },
                ],
            }
            if thinking == "enabled":
                message["reasoning_content"] = "supervisor reasoning"
            finish_reason = "tool_calls"
        elif len(requests) == 2:
            assert tool_names == {
                "FileReadTool",
                "FileWriteTool",
                "FileEditTool",
                "GrepTool",
                "GlobTool",
                "BashTool",
                "TodoUpdateTool",
                "NotepadAppendTool",
                "NotepadReadTool",
            }
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "write-1",
                        "type": "function",
                        "function": {
                            "name": "FileWriteTool",
                            "arguments": json.dumps({"file_path": "hello.txt", "content": "你好"}),
                        },
                    }
                ],
            }
            if thinking == "enabled":
                message["reasoning_content"] = "test-reasoning-context"
            finish_reason = "tool_calls"
        elif len(requests) == 3:
            assert "TodoUpdateTool" in tool_names
            assistant = next(m for m in payload["messages"] if m["role"] == "assistant")
            if thinking == "enabled":
                assert assistant["reasoning_content"] == "test-reasoning-context"
            result = payload["messages"][-1]
            assert result["role"] == "tool"
            assert result["tool_call_id"] == "write-1"
            assert "Wrote" in result["content"]
            message = {"role": "assistant", "content": "文件已创建"}
            finish_reason = "stop"
        elif len(requests) == 4:
            assert len(requests) == 4
            assert tool_names == {"TodoWriteTool", "CallSearchAgentTool", "CallCodeAgentTool"}
            result = payload["messages"][-1]
            assert result["role"] == "tool"
            assert result["tool_call_id"] == "code-1"
            assert json.loads(result["content"])["summary"] == "文件已创建"
            if thinking == "enabled":
                assert payload["messages"][2]["reasoning_content"] == "supervisor reasoning"
            message = {"role": "assistant", "content": "Implementation delegated and reviewed"}
            finish_reason = "stop"
        else:
            assert len(requests) == 5
            assert tool_names == {"FileReadTool", "GrepTool", "GlobTool", "NotepadReadTool"}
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
            finish_reason = "stop"
        return httpx.Response(
            200,
            json={
                "id": f"response-{len(requests)}",
                "object": "chat.completion",
                "created": 1,
                "model": "deepseek-flash",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    real_class = deepseek_provider.DeepSeekChatModel
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        monkeypatch.setattr(
            deepseek_provider,
            "DeepSeekChatModel",
            lambda **kwargs: real_class(http_client=client, **kwargs),
        )
        monkeypatch.setattr(nodes, "create_model", providers.create_model)
        monkeypatch.setattr(code_agent, "create_model", providers.create_model)
        answer = run_task("创建 hello.txt", state)
        assert "文件已创建" in answer
        assert "Status: PASSED" in answer
    assert len(requests) == 5
    assert (state.workspace / "hello.txt").read_text(encoding="utf-8") == "你好"
