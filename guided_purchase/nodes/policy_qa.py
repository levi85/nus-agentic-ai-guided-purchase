"""Branch 1 - Policy Q&A: retrieve clauses (Chroma) -> draft answer with citations -> grounded? -> escalate."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from guided_purchase import llm, rag, templates
from guided_purchase.config import settings
from guided_purchase.guardrails.output import citations
from guided_purchase.nodes.entry import thread_id, turn_text
from guided_purchase.policy import rules
from guided_purchase.state import AgentState, Outcome
from guided_purchase.tools import call_mcp

INSUFFICIENT = "INSUFFICIENT_POLICY"

DRAFT_PROMPT = f"""You answer employees' questions about the agency's procurement manual.
Use ONLY the clauses and rule-engine facts provided. Rule-engine facts are authoritative: when the question
mentions an amount, state the purchase option they give and use the clause for that option.
Cite every statement with its clause id in square brackets, e.g. [PM-3].
Be concise (under 150 words) and practical. Do not invent thresholds, numbers or rules.
If the clauses do not answer the question, reply with exactly {INSUFFICIENT} and nothing else."""

JUDGE_PROMPT = """You check whether an answer is fully supported by the policy clauses and rule-engine facts given.
grounded=true only if every factual claim in the answer is stated in, or directly follows from, that evidence,
it agrees with the rule-engine facts (right purchase option and approver for the amount), and it actually
addresses the question. List any unsupported or contradicted claims."""


class GroundingVerdict(BaseModel):
    grounded: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    reason: str = ""


async def retrieve_policy(state: AgentState) -> dict[str, Any]:
    question = turn_text(state)
    clauses = await asyncio.to_thread(rag.search_policy, question, 4)
    # Amounts in the question: Python decides the option, and its clauses join the evidence by exact id.
    facts, fact_clauses = rules.rule_facts(question)
    have = {c["clause_id"] for c in clauses}
    clauses += [{**c, "relevance": 1.0, "added_by": "rule_engine"}
                for c in rag.get_clauses([c for c in fact_clauses if c not in have])]
    return {"policy": {"question": question, "clauses": clauses, "rule_facts": facts}}


def _evidence(policy: dict[str, Any]) -> str:
    text = "Clauses:\n" + "\n\n".join(f"[{c['clause_id']}] {c['title']}: {c['text']}" for c in policy.get("clauses", []))
    if policy.get("rule_facts"):
        text += "\n\nFacts from the agency's rule engine (authoritative):\n- " + "\n- ".join(policy["rule_facts"])
    return text


async def draft_answer(state: AgentState) -> dict[str, Any]:
    policy = dict(state.get("policy", {}))
    answer = await llm.generate(DRAFT_PROMPT, f"{_evidence(policy)}\n\nQuestion: {policy.get('question', '')}")
    policy["answer"] = (answer or INSUFFICIENT).strip()
    return {"policy": policy}


async def grounding_check(state: AgentState) -> dict[str, Any]:
    policy = dict(state.get("policy", {}))
    clauses = policy.get("clauses", [])
    answer = policy.get("answer", "")
    retrieved = {c["clause_id"] for c in clauses}
    cited = citations(answer)
    top = max((c.get("relevance", 0.0) for c in clauses), default=0.0)

    problems = []
    if INSUFFICIENT in answer:
        problems.append("the manual does not appear to cover this question")
    if top < settings.policy_min_relevance:
        problems.append(f"no sufficiently relevant clause found (best match {top:.2f})")
    if not cited:
        problems.append("the draft answer cites no clause")
    if cited - retrieved:
        problems.append(f"the draft cites clauses that were not retrieved: {sorted(cited - retrieved)}")

    judge = None
    if not problems:
        evidence = f"Question: {policy.get('question')}\n\n{_evidence(policy)}\n\nAnswer to check:\n{answer}"
        judge = await llm.structured(GroundingVerdict, JUDGE_PROMPT, evidence, role="judge")
        if judge is not None and not judge.grounded:
            problems.append("grounding check failed: " + (judge.reason or "; ".join(judge.unsupported_claims)))

    policy.update(grounded=not problems, grounding_problems=problems,
                  judge=judge.model_dump() if judge else {"skipped": bool(problems), "available": judge is not None})
    update: dict[str, Any] = {"policy": policy}
    if not problems:
        update.update(outcome=Outcome.POLICY_ANSWER.value, draft=answer)
    return update


def route_after_grounding(state: AgentState) -> Literal["output_guardrail", "escalate"]:
    return "output_guardrail" if state.get("policy", {}).get("grounded") else "escalate"


async def escalate(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    policy = state.get("policy", {})
    reason = "; ".join(policy.get("grounding_problems", [])) or "answer could not be grounded in policy"
    try:
        ticket = await call_mcp("create_escalation", thread_id=thread_id(config),
                                question=policy.get("question", ""), reason=reason)
    except Exception as error:
        ticket = {"ticket_id": None, "error": str(error)}
    return {"escalation": ticket, "outcome": Outcome.ESCALATION.value,
            "draft": templates.escalation(ticket.get("ticket_id"), reason)}
