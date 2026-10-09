import json
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from mokioclaw.agents import search_agent
from mokioclaw.tools import web_search_tool


@pytest.fixture(autouse=True)
def isolate_tavily_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


def install_client(monkeypatch, **kwargs):
    client = Mock(**kwargs)
    factory = Mock(return_value=client)
    monkeypatch.setattr(web_search_tool, "TavilyClient", factory)
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    return factory, client


def source(url="https://example.org/docs"):
    return {"title": "Docs", "url": url, "content": "Reliable facts", "score": 0.9}


def call(query="official docs", *, name="WebSearchTool", id="search-1", **args):
    return {"name": name, "args": {"query": query, **args}, "id": id, "type": "tool_call"}


def install_model(monkeypatch, *responses):
    snapshots = []
    remaining = iter(responses)

    def invoke(messages):
        snapshots.append(list(messages))
        return next(remaining)

    model = Mock()
    model.bind_tools.return_value = model
    model.invoke.side_effect = invoke
    monkeypatch.setattr(search_agent, "create_model", lambda: model)
    return model, snapshots


def test_missing_key_does_not_construct_client(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(web_search_tool, "TavilyClient", factory)
    assert web_search_tool.WebSearchTool().run("docs") == {
        "ok": False,
        "error": "missing TAVILY_API_KEY",
    }
    factory.assert_not_called()


def test_tavily_normalizes_results_and_requests_answer(monkeypatch):
    factory, client = install_client(
        monkeypatch,
        **{"search.return_value": {"answer": "Facts", "results": [{**source(), "extra": 1}]}},
    )
    assert web_search_tool.WebSearchTool().run("docs", max_results=3) == {
        "ok": True,
        "query": "docs",
        "answer": "Facts",
        "results": [source()],
    }
    factory.assert_called_once_with(api_key="test-key")
    client.search.assert_called_once_with(query="docs", include_answer=True, max_results=3)


def test_tavily_handles_empty_results_and_errors(monkeypatch):
    _, client = install_client(monkeypatch, **{"search.return_value": {"answer": None}})
    tool = web_search_tool.WebSearchTool()
    assert tool.run("docs") == {"ok": True, "query": "docs", "answer": "", "results": []}
    client.search.side_effect = RuntimeError("service unavailable")
    result = tool.run("docs")
    assert result["ok"] is False
    assert "service unavailable" in result["error"]


@pytest.mark.parametrize("query,max_results", [(" ", 5), ("docs", 0), ("docs", 21)])
def test_invalid_search_input_does_not_call_api(monkeypatch, query, max_results):
    factory, _ = install_client(monkeypatch)
    assert web_search_tool.WebSearchTool().run(query, max_results)["ok"] is False
    factory.assert_not_called()


def test_react_context_observations_events_and_source_deduplication(monkeypatch):
    install_client(
        monkeypatch,
        **{"search.return_value": {"answer": "Facts", "results": [source(), source()]}},
    )
    model, snapshots = install_model(
        monkeypatch,
        AIMessage(content="", tool_calls=[call(), call("more docs", id="search-2")]),
        AIMessage(content="Research summary"),
    )
    state = {"task": "Research a library", "research_notes": [{"summary": "Previous findings"}]}
    events = []
    result = search_agent.run_search_agent(state, "Find official sources", writer=events.append)
    assert result["ok"] is True
    assert result["queries"] == ["official docs", "more docs"]
    assert result["sources"] == [source()]
    assert "Research summary" in result["summary"]
    assert source()["url"] in result["summary"]
    assert isinstance(snapshots[0][0], SystemMessage)
    assert snapshots[0][0].content == search_agent.SEARCH_AGENT_PROMPT
    assert isinstance(snapshots[0][1], HumanMessage)
    assert json.loads(snapshots[0][1].content) == {
        **state,
        "instruction": "Find official sources",
    }
    tools = model.bind_tools.call_args.args[0]
    assert [tool.name for tool in tools] == ["WebSearchTool"]
    observations = [message for message in snapshots[1] if isinstance(message, ToolMessage)]
    assert [message.tool_call_id for message in observations] == ["search-1", "search-2"]
    assert all(json.loads(message.content)["ok"] for message in observations)
    assert result["messages"][-1].text == "Research summary"
    tool_events = [e for e in events if e["type"] in {"tool_call", "search_results"}]
    assert tool_events == result["tool_events"]
    assert [event["type"] for event in tool_events] == [
        "tool_call",
        "search_results",
        "tool_call",
        "search_results",
    ]
    assert tool_events[1]["result"]["results"] == [source(), source()]
    assert state == {
        "task": "Research a library",
        "research_notes": [{"summary": "Previous findings"}],
    }


@pytest.mark.parametrize("answer", ["Collected answer", ""])
def test_loop_limit_retains_research_without_extra_model_calls(monkeypatch, answer):
    install_client(
        monkeypatch, **{"search.return_value": {"answer": answer, "results": [source()]}}
    )
    model, _ = install_model(
        monkeypatch,
        AIMessage(content="Searching", tool_calls=[call()]),
        AIMessage(content="Searching again", tool_calls=[call(id="search-2")]),
    )
    result = search_agent.run_search_agent({"task": "Research"}, "docs", max_loops=2)
    assert model.invoke.call_count == 2
    assert (answer or source()["content"]) in result["summary"]
    assert result["sources"] == [source()]
    assert isinstance(result["messages"][-1], ToolMessage)


@pytest.mark.parametrize(
    "tool_call,error",
    [
        (call(), "missing TAVILY_API_KEY"),
        (call(name="FileWriteTool"), "Unknown tool"),
        (call(max_results="invalid"), "ValidationError"),
    ],
)
def test_failed_tools_are_observations_and_events(monkeypatch, tool_call, error):
    model, snapshots = install_model(
        monkeypatch,
        AIMessage(content="", tool_calls=[tool_call]),
        AIMessage(content=""),
    )
    result = search_agent.run_search_agent({}, "Research")
    observation = snapshots[1][-1]
    assert isinstance(observation, ToolMessage)
    assert observation.status == "error"
    assert error in json.loads(observation.content)["error"]
    assert error in result["summary"]
    assert result["tool_events"][1]["result"]["ok"] is False
    assert result["sources"] == []
    assert model.invoke.call_count == 2


def test_no_tool_calls_returns_immediately(monkeypatch):
    model, _ = install_model(monkeypatch, AIMessage(content="Existing notes are sufficient"))
    result = search_agent.run_search_agent({}, "Research")
    assert result["summary"] == "Existing notes are sufficient"
    assert result["queries"] == result["sources"] == result["tool_events"] == []
    model.invoke.assert_called_once()


def test_invalid_model_tool_call_is_rejected(monkeypatch):
    install_model(
        monkeypatch,
        AIMessage(
            content="",
            invalid_tool_calls=[
                {"name": "WebSearchTool", "args": "{", "id": "bad", "error": "invalid JSON"}
            ],
        ),
    )
    with pytest.raises(ValueError, match="invalid tool-call arguments"):
        search_agent.run_search_agent({}, "Research")


def test_invalid_loop_limit_does_not_create_model(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(search_agent, "create_model", factory)
    with pytest.raises(ValueError, match="max_loops"):
        search_agent.run_search_agent({}, "Research", max_loops=0)
    factory.assert_not_called()
