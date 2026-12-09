"""L2 fallback: Tavily web search. Optional; enabled only when TAVILY_API_KEY is set."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from guided_purchase.config import settings

log = logging.getLogger(__name__)


async def web_search(query: str, max_results: int = 5) -> dict[str, Any]:
    if not settings.tavily_api_key:
        return {"enabled": False, "results": [], "note": "Web search is not configured (TAVILY_API_KEY is empty)."}
    try:
        from langchain_tavily import TavilySearch

        # Reads TAVILY_API_KEY from the environment (.env is loaded by config).
        search = TavilySearch(max_results=max_results, topic="general", search_depth="basic")
        raw = await asyncio.to_thread(search.invoke, {"query": f"{query} price supplier Singapore"})
        results = [
            {"title": r.get("title"), "url": r.get("url"), "snippet": (r.get("content") or "")[:300]}
            for r in (raw.get("results", []) if isinstance(raw, dict) else [])
        ]
        return {"enabled": True, "results": results}
    except Exception as error:
        log.warning("tavily failed: %s", error)
        return {"enabled": True, "results": [], "error": f"{type(error).__name__}: {error}"}
