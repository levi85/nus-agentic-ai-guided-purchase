"""FastMCP client: remote over Streamable HTTP when MCP_SERVER_URL is set, otherwise in-memory."""

from __future__ import annotations

from typing import Any

from fastmcp import Client

from guided_purchase.config import settings


class ToolError(RuntimeError):
    pass


async def call_mcp(name: str, **arguments: Any) -> dict[str, Any]:
    if settings.mcp_url:
        target: Any = settings.mcp_url
    else:
        from guided_purchase.mcp_server import mcp

        target = mcp
    async with Client(target) as client:
        result = await client.call_tool(name, arguments, raise_on_error=False)
    if result.is_error:
        message = " ".join(getattr(block, "text", "") for block in result.content) or "tool error"
        raise ToolError(f"{name}: {message}")
    data = result.data if result.data is not None else result.structured_content
    return data if isinstance(data, dict) else {"result": data}
