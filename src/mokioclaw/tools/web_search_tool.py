"""Web research through Tavily, with a small, stable result schema."""

import os

from tavily import TavilyClient


class WebSearchTool:
    def run(self, query: str, max_results: int = 5) -> dict:
        """Search the web for factual information and return an answer and source excerpts."""
        api_key = os.environ.get("TAVILY_API_KEY", "").strip()
        if not api_key:
            return {"ok": False, "error": "missing TAVILY_API_KEY"}
        if not query.strip():
            return {"ok": False, "query": query, "error": "query must not be empty"}
        if not 1 <= max_results <= 20:
            return {"ok": False, "query": query, "error": "max_results must be between 1 and 20"}
        try:
            response = TavilyClient(api_key=api_key).search(
                query=query, include_answer=True, max_results=max_results
            )
            results = [
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "content": item.get("content", ""),
                    "score": item.get("score"),
                }
                for item in response.get("results", [])
            ]
            return {
                "ok": True,
                "query": query,
                "answer": response.get("answer") or "",
                "results": results,
            }
        except Exception as exc:
            # SDK failures are observations the agent can use to revise its search.
            return {"ok": False, "query": query, "error": f"{type(exc).__name__}: {exc}"}
