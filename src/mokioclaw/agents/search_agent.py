"""A bounded ReAct agent with web search as its only external capability."""

import json
from collections.abc import Callable, Mapping
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool

from mokioclaw.graph.context import DEFAULT_CONTEXT_TOKEN_LIMIT, fit_messages
from mokioclaw.providers import create_model
from mokioclaw.tools.web_search_tool import WebSearchTool

SEARCH_AGENT_PROMPT = """You are searchAgent, a focused research specialist.

Your only external capability is WebSearchTool. Search for reliable information
needed by the planner and codeAgent.

Rules:
- Use WebSearchTool for factual research.
- Prefer official or encyclopedia-style sources when available.
- Return a concise research summary and list the useful source URLs.
- Do not write files or produce application code.
"""


def run_search_agent(
    state: Mapping[str, Any],
    instruction: str,
    *,
    writer: Callable[[dict], None] | None = None,
    max_loops: int = 4,
) -> dict:
    """Research a task; return the summary, sources, conversation and streamed tool events.

    Sources are deduplicated by URL. If the model uses every turn for tools,
    summarize the collected answers/excerpts without exceeding the turn budget.
    """
    if max_loops < 1:
        raise ValueError("max_loops must be >= 1")
    tool = StructuredTool.from_function(func=WebSearchTool().run, name="WebSearchTool")
    agent = create_model().bind_tools([tool])
    messages: list[BaseMessage] = [
        SystemMessage(content=SEARCH_AGENT_PROMPT),
        HumanMessage(
            content=json.dumps(
                {
                    "task": state.get("task", ""),
                    "instruction": instruction,
                    "research_notes": state.get("research_notes", []),
                },
                ensure_ascii=False,
            )
        ),
    ]
    queries: list[str] = []
    sources: list[dict] = []
    source_urls: set[str] = set()
    answers: list[str] = []
    errors: list[str] = []
    tool_events: list[dict] = []
    summary = ""

    def emit(event: dict) -> None:
        tool_events.append(event)
        if writer is not None:
            writer(event)

    for step in range(1, max_loops + 1):
        messages[:] = fit_messages(
            agent,
            messages,
            token_limit=state.get("context_token_limit", DEFAULT_CONTEXT_TOKEN_LIMIT),
        )
        if writer is not None:
            writer(
                {
                    "type": "model_start",
                    "node": "searchAgent",
                    "step": step,
                    "max_loops": max_loops,
                    "message_count": len(messages),
                    "messages": list(messages),
                }
            )
        response = agent.invoke(messages)
        messages.append(response)
        if writer is not None:
            writer(
                {"type": "model_response", "node": "searchAgent", "step": step, "message": response}
            )
        if response.invalid_tool_calls:
            raise ValueError("Search agent returned invalid tool-call arguments")
        if not response.tool_calls:
            summary = response.text.strip()
            if writer is not None:
                writer({"type": "final", "node": "searchAgent", "step": step, "summary": summary})
            break
        for action_index, call in enumerate(response.tool_calls, start=1):
            metadata = {
                "node": "searchAgent",
                "step": step,
                "tool": call["name"],
                "tool_call_id": call["id"],
                "action_index": action_index,
                "action_count": len(response.tool_calls),
            }
            emit({"type": "tool_call", **metadata, "args": call["args"]})
            query = call["args"].get("query")
            if call["name"] == tool.name and isinstance(query, str):
                queries.append(query)
            try:
                if call["name"] != tool.name:
                    raise ValueError(f"Unknown tool: {call['name']}")
                result = tool.invoke(call["args"])
            except Exception as exc:
                result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if result["ok"]:
                if result.get("answer"):
                    answers.append(result["answer"])
                for source in result.get("results", []):
                    url = source.get("url")
                    if url and url not in source_urls:
                        source_urls.add(url)
                        sources.append(source)
            else:
                errors.append(result["error"])
            messages.append(
                ToolMessage(
                    content=json.dumps(result, ensure_ascii=False),
                    name=call["name"],
                    tool_call_id=call["id"],
                    status="success" if result["ok"] else "error",
                )
            )
            emit({"type": "search_results", **metadata, "result": result})
    else:
        if writer is not None:
            writer({"type": "loop_limit", "node": "searchAgent", "step": max_loops})

    if not summary:
        excerpts = answers or [source["content"][:500] for source in sources if source["content"]]
        summary = "\n\n".join(dict.fromkeys(excerpts))
        if not summary:
            summary = "No research results collected."
        if errors:
            summary += "\nSearch errors: " + "; ".join(dict.fromkeys(errors))
    missing_urls = [source["url"] for source in sources if source["url"] not in summary]
    if missing_urls:
        summary += "\n\nSources:\n" + "\n".join(missing_urls)
    return {
        "ok": True,
        "summary": summary,
        "queries": queries,
        "sources": sources,
        "messages": messages,
        "tool_events": tool_events,
    }
