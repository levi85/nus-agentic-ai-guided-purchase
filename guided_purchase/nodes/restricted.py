"""Branch 3 - Restricted Items: flag -> interrupt (state persisted by the checkpointer)
-> human expert review -> Purchase Executive decision -> outcome to the employee.

Both reviews are LangGraph interrupts. Resume with {"decision": "approve"|"reject", "note": "...", "reviewer": "..."}
(or a string starting with approve/reject). Anything unclear counts as reject (fail safe).
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from guided_purchase import templates
from guided_purchase.nodes.entry import thread_id, turn_text
from guided_purchase.state import AgentState, Outcome
from guided_purchase.tools import call_mcp


def _item(state: AgentState) -> str:
    described = (state.get("fields") or {}).get("product_description")
    text = described or turn_text(state)
    return " ".join(text.split())[:120]


async def flag_restricted(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    flag = dict(state.get("restricted") or {})
    item = _item(state)
    try:
        case = await call_mcp("open_restricted_case", thread_id=thread_id(config), item=item,
                              category=flag.get("category", "restricted"), reason=flag.get("reason", ""),
                              matched_terms=flag.get("terms", []))
    except Exception as error:  # record-keeping failed: still hold the request for review
        case = {"case_id": "RC-UNRECORDED", "status": "awaiting_expert", "error": str(error)}
    flag.update(item=item, case_id=case["case_id"], status=case["status"])
    notice = templates.restricted_pending(case["case_id"], item, flag.get("category", "restricted"))
    return {"restricted": flag, "messages": [AIMessage(notice)]}


def parse_review(value: Any) -> dict[str, str]:
    if isinstance(value, dict):
        decision, note, reviewer = str(value.get("decision", "")), str(value.get("note", "")), str(value.get("reviewer", ""))
    else:
        text = str(value).strip()
        decision, _, note = text.partition(":")
        reviewer = ""
    decision = decision.strip().lower()
    approved = decision.startswith(("approve", "yes", "y"))
    return {"decision": "approve" if approved else "reject", "note": note.strip()[:1000], "reviewer": reviewer[:100]}


def _review_payload(state: AgentState, kind: str, role: str) -> dict[str, Any]:
    flag = state.get("restricted", {})
    return {
        "type": kind, "role": role, "case_id": flag.get("case_id"), "item": flag.get("item"),
        "category": flag.get("category"), "matched_terms": flag.get("terms", []), "reason": flag.get("reason"),
        "request_text": turn_text(state)[:1500], "fields": state.get("fields") or {},
        "expert": (state.get("reviews") or {}).get("expert"), "options": ["approve", "reject"],
    }


async def _record(case_id: str, stage: str, review: dict[str, str]) -> None:
    try:
        await call_mcp("record_approval_decision", case_id=case_id, stage=stage, **review)
    except Exception:
        pass  # the decision is still kept in graph state and shown to the employee


async def expert_review(state: AgentState) -> dict[str, Any]:
    review = parse_review(interrupt(_review_payload(state, "expert_review", "Safety expert")))
    await _record(state["restricted"]["case_id"], "expert", review)
    return {"reviews": {**(state.get("reviews") or {}), "expert": review}}


async def executive_decision(state: AgentState) -> dict[str, Any]:
    review = parse_review(interrupt(_review_payload(state, "executive_decision", "Purchase Executive")))
    await _record(state["restricted"]["case_id"], "executive", review)
    return {"reviews": {**(state.get("reviews") or {}), "executive": review}}


def approval_outcome(state: AgentState) -> dict[str, Any]:
    flag, reviews = state.get("restricted", {}), state.get("reviews", {})
    case = {"case_id": flag.get("case_id"), "item": flag.get("item"), **reviews}
    status = "approved" if reviews.get("executive", {}).get("decision") == "approve" else "rejected"
    return {"restricted": {**flag, "status": status}, "outcome": Outcome.APPROVAL_OUTCOME.value,
            "draft": templates.approval_outcome(case)}
