"""Expose the price catalogue as an MCP server (Streamable HTTP, m3_src2 pattern).

Run:  python services/catalog_mcp_server.py   ->  http://localhost:8000/mcp
Then: CATALOG_MCP_URL=http://localhost:8000/mcp guided-purchase
"""

from __future__ import annotations

import json

from fastmcp import FastMCP
from mcp.types import ToolAnnotations

from guided_purchase.tools.catalog import search_items

mcp = FastMCP("Procurement Price Catalogue")
READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)


@mcp.tool(annotations=READ_ONLY)
def search_catalog(query: str) -> str:
    """Search the internal price catalogue. Pass a short product or service phrase, e.g. 'laptop'."""
    return json.dumps({"query": query, "items": search_items(query)})


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8000)
