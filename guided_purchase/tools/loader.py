"""Pick the price-research tools: remote MCP catalogue if configured, else in-process."""

from __future__ import annotations

from langchain_core.tools import BaseTool

from guided_purchase.config import settings
from guided_purchase.tools.catalog import search_catalog
from guided_purchase.tools.web_search import web_price_tool


async def price_tools() -> list[BaseTool]:
    if settings.catalog_mcp_url:
        from langchain.mcp import MCPAdapter  # beta API used in m3_exe3

        async with MCPAdapter(settings.catalog_mcp_url) as adapter:
            tools = list(await adapter.list_tools())
    else:
        tools = [search_catalog]
    web = web_price_tool()
    return tools + ([web] if web else [])
