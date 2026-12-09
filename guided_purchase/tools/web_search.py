"""Optional market-price search via Tavily (m3_src3). Enabled only when TAVILY_API_KEY is set."""

from __future__ import annotations

import json

from langchain_core.tools import BaseTool, tool

from guided_purchase.config import settings


def web_price_tool() -> BaseTool | None:
    if not settings.tavily_api_key:
        return None
    from langchain_tavily import TavilySearch

    search = TavilySearch(max_results=5, topic="general", search_depth="basic")

    @tool
    def search_market_prices(query: str) -> str:
        """Search the web for current Singapore market prices of a product or service."""
        result = search.invoke({"query": f"{query} price SGD Singapore"})
        hits = [{"title": r.get("title"), "url": r.get("url"), "content": r.get("content", "")[:500]}
                for r in result.get("results", [])]
        return json.dumps({"query": query, "results": hits})

    return search_market_prices
