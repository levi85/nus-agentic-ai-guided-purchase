"""LLM explanation of the fixed decision, then the output guardrail."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage

from guided_purchase import llm
from guided_purchase.guardrails.output import check_output, template_advice
from guided_purchase.state import AdvisorState, ModeDecision

FLAG_MEANINGS = {
    "value_near_threshold": "The estimate is within 10% of a threshold; double-check it before committing to this mode.",
    "possible_split_purchase": "Combined with recent spend on the same item, the requirement crosses a higher threshold (anti-splitting rule).",
    "value_unknown": "No value estimate was available, so the most rigorous mode applies until one is established.",
    "urgent_but_tender_lead_time": "The need is urgent but a Tender has minimum lead times; plan early or seek advice.",
    "policy_research_failed": "Policy retrieval failed; verify the cited sections manually.",
    "policy_evidence_missing": "A cited policy section could not be found; verify manually.",
}

SYSTEM = (
    "You are a procurement advisor writing guidance for an officer. Explain the supplied decision "
    "faithfully in under 180 words: name the procurement mode exactly as given, the estimated value and "
    "how it was derived, the next steps from the cited policy passages, and any flags (use flag_meanings; "
    "if there are no flags, say nothing about flags). Do not change the "
    "mode, invent thresholds, or claim any purchase, award or approval has happened unless the approval "
    "field says so. Cite policy sections like (PM-3)."
)


async def summarize(state: AdvisorState) -> dict[str, Any]:
    decision = ModeDecision(**state["decision"])
    reports = state.get("specialist_reports", {})
    case = {
        "request": state.get("request"),
        "decision": decision.model_dump(mode="json"),
        "approval": state.get("approval"),
        "flag_meanings": {f: FLAG_MEANINGS.get(f.split(":")[0], f) for f in decision.flags},
        "price_evidence": reports.get("price_research"),
        "policy_passages": [
            {"section": p.get("section"), "text": p.get("text")}
            for p in reports.get("policy_research", {}).get("passages", [])
        ],
    }
    try:
        reply = await llm.chat_model().ainvoke([("system", SYSTEM), ("human", json.dumps(case, indent=2))])
        draft = str(reply.content)
    except Exception as error:  # m9 pattern: degrade to a deterministic summary
        draft = template_advice(decision) + f"\n(LLM summary unavailable: {type(error).__name__})"
    return {"final_advice": draft}


def output_guardrails(state: AdvisorState) -> dict[str, Any]:
    decision = ModeDecision(**state["decision"])
    advice, issues = check_output(state.get("final_advice", ""), decision)
    approval = state.get("approval") or {}
    if approval.get("required") and not approval.get("approved"):
        advice += "\n\nApproval was not given: do not approach suppliers until the approving authority signs off."
    return {"final_advice": advice, "messages": [AIMessage(advice)], "output_issues": issues}
