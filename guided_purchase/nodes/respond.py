"""Output guardrail: grounding, PII, policy compliance and tone, with per-outcome templates as fallback."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

from guided_purchase import templates
from guided_purchase.guardrails.output import finalize
from guided_purchase.state import AgentState, Outcome


def output_guardrail(state: AgentState) -> dict[str, Any]:
    outcome = state.get("outcome", "")
    draft = state.get("draft", "")

    if outcome == Outcome.POLICY_ANSWER.value:
        clauses = state.get("policy", {}).get("clauses", [])
        final, issues = finalize(draft, templates.policy_answer_from_clauses(clauses),
                                 allowed_clauses={c["clause_id"] for c in clauses})
    elif outcome == Outcome.PURCHASE_RECOMMENDATION.value:
        rec = state.get("recommendation", {})
        final, issues = finalize(draft, templates.recommendation(rec), allowed_clauses=set(rec.get("allowed_clauses", [])),
                                 option=rec.get("option"), approval_granted=False)
    elif outcome == Outcome.APPROVAL_OUTCOME.value:
        final, issues = finalize(draft, draft, allowed_clauses={"PM-9", "PM-10"}, require_citation=False)
    else:  # escalation / incomplete: already deterministic templates
        final, issues = finalize(draft, draft, allowed_clauses=set(), require_citation=False)

    return {"final": final, "output_issues": issues, "messages": [AIMessage(final)]}
