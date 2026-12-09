"""Price-research specialist: a small ReAct loop over catalogue tools (local or MCP).

Same idiom as m3_src1: the LLM picks the search phrase; Python reads the price from tool output.
A fallback calls the catalogue directly if the model makes no tool call.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from guided_purchase import llm
from guided_purchase.config import settings
from guided_purchase.state import AdvisorState, PurchaseRequest
from guided_purchase.tools.catalog import search_items
from guided_purchase.tools.loader import price_tools

SYSTEM = (
    "You estimate prices for a procurement officer. Call search_catalog with a short product phrase "
    "(1-3 words). If nothing relevant is found, try one simpler phrase. Then reply 'done'."
)


def _text(content: Any) -> str:
    """Tool content may be a string or a list of MCP content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def _catalog_items(messages: list) -> list[dict]:
    items = []
    for m in messages:
        if isinstance(m, ToolMessage):
            try:
                items += json.loads(_text(m.content)).get("items", [])
            except (json.JSONDecodeError, AttributeError):
                continue
    return items


async def price_research(state: AdvisorState) -> dict[str, Any]:
    request = PurchaseRequest(**(state.get("request") or {}))
    if request.est_total_sgd is not None or request.est_unit_price_sgd is not None:
        report = {"agent": "price_research", "skipped": "officer supplied a price estimate", "unit_price_sgd": None}
        return {"specialist_reports": {"price_research": report}}

    tools = {t.name: t for t in await price_tools()}
    model = llm.chat_model().bind_tools(list(tools.values()))
    messages: list = [SystemMessage(SYSTEM), HumanMessage(f"Find a unit price for: {request.item_description}")]
    tool_calls = 0
    for _ in range(settings.max_tool_rounds):
        ai: AIMessage = await model.ainvoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            break
        for call in ai.tool_calls:
            tool = tools.get(call["name"])
            output = await tool.ainvoke(call["args"]) if tool else f"unknown tool {call['name']}"
            messages.append(ToolMessage(_text(output), tool_call_id=call["id"]))
            tool_calls += 1

    items = _catalog_items(messages)
    source = "llm_tool_calls"
    if not items:  # fallback_search from m3_src1
        items, source = search_items(request.item_description or ""), "fallback_direct_search"
    best = items[0] if items else None
    report = {
        "agent": "price_research",
        "source": source,
        "tool_calls": tool_calls,
        "matched_item": best,
        "alternatives": items[1:4],
        "unit_price_sgd": best["unit_price_sgd"] if best else None,
    }
    return {"specialist_reports": {"price_research": report}}
