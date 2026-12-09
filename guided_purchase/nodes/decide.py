"""Rule-based decision, evidence review, and the approval interrupt."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from guided_purchase.policy import store
from guided_purchase.policy.thresholds import decide_mode
from guided_purchase.state import AdvisorState, ModeDecision, ProcurementMode, PurchaseRequest


def decide(state: AdvisorState) -> dict[str, Any]:
    request = PurchaseRequest(**(state.get("request") or {}))
    price = state.get("specialist_reports", {}).get("price_research", {})
    decision = decide_mode(request, price.get("unit_price_sgd"))
    pending = ["est_total_sgd"] if "value_unknown" in decision.flags else []
    return {"decision": decision.model_dump(mode="json"), "pending_questions": pending}


def review(state: AdvisorState) -> dict[str, Any]:
    """Checklist review (m5_src2 evidence_review): is the decision backed by policy text?

    Sections the rules cite but RAG didn't return are fetched by id and added to the evidence.
    """
    decision = ModeDecision(**state["decision"])
    request = PurchaseRequest(**(state.get("request") or {}))
    policy = dict(state.get("specialist_reports", {}).get("policy_research", {}))
    retrieved = set(policy.get("sections", []))
    flags = list(decision.flags)

    missing = [s for s in decision.policy_citations if s not in retrieved]
    added = store.sections_by_id(missing)
    still_missing = sorted(set(missing) - {p["section"] for p in added})
    if still_missing:
        flags.append(f"policy_evidence_missing:{','.join(still_missing)}")
    if request.urgency == "urgent" and decision.mode is ProcurementMode.TENDER:
        flags.append("urgent_but_tender_lead_time")
    if policy.get("error"):
        flags.append("policy_research_failed")
    update: dict[str, Any] = {"decision": decision.model_copy(update={"flags": flags}).model_dump(mode="json")}
    if added:
        policy["passages"] = [*policy.get("passages", []), *added]
        policy["sections"] = sorted(retrieved | {p["section"] for p in added})
        policy["cited_sections_fetched_by_id"] = [p["section"] for p in added]
        update["specialist_reports"] = {"policy_research": policy}
    return update


def approval(state: AdvisorState) -> dict[str, Any]:
    decision = ModeDecision(**state["decision"])
    if not decision.requires_approval:
        return {"approval": {"required": False}}
    answer = interrupt({
        "type": "approval",
        "decision": decision.model_dump(mode="json"),
        "question": f"{decision.mode.value} needs approving-authority sign-off. Approve? (yes / no + note)",
    })
    text = str(answer).strip()
    return {"approval": {"required": True, "approved": text.lower().startswith(("y", "approve")), "note": text}}
