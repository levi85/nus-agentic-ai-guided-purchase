"""Policy-research specialist: RAG over the procurement manual, in-process or via A2A."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from guided_purchase.config import settings
from guided_purchase.policy import store
from guided_purchase.state import PurchaseRequest, merge_reports


class PolicyState(TypedDict, total=False):
    request: dict[str, Any]
    specialist_reports: Annotated[dict[str, dict[str, Any]], merge_reports]


def build_query(request: PurchaseRequest) -> str:
    parts = [f"Procurement mode and approval rules for buying {request.item_description or 'an item'}"]
    if request.category:
        parts.append(f"({request.category})")
    parts.append("value thresholds for Small Value Purchase, Quotation and Tender; how to estimate value")
    if request.prior_spend_same_item_12m_sgd:
        parts.append("aggregation of repeat purchases and anti-splitting")
    if request.sole_source_reason:
        parts.append(f"limited procurement justification: {request.sole_source_reason}")
    return "; ".join(parts)


def local_policy_report(query: str) -> dict[str, Any]:
    passages = store.search_policy(query, k=4)
    return {
        "agent": "policy_research",
        "source": "local-chroma",
        "query": query,
        "sections": sorted({p["section"] for p in passages}),
        "passages": passages,
    }


async def research_policy(state: PolicyState) -> dict[str, Any]:
    query = build_query(PurchaseRequest(**(state.get("request") or {})))
    try:
        if settings.policy_a2a_url:
            from guided_purchase.a2a_client import call_specialist

            report = await call_specialist(settings.policy_a2a_url, {"query": query})
            report["source"] = f"a2a:{settings.policy_a2a_url}"
        else:
            report = local_policy_report(query)
    except Exception as error:  # evidence missing is reported, not fatal; review flags it
        report = {"agent": "policy_research", "query": query, "error": f"{type(error).__name__}: {error}",
                  "sections": [], "passages": []}
    return {"specialist_reports": {"policy_research": report}}


def build_graph():
    builder = StateGraph(PolicyState)
    builder.add_node("research_policy", research_policy)
    builder.add_edge(START, "research_policy")
    builder.add_edge("research_policy", END)
    return builder.compile()


graph = build_graph()
