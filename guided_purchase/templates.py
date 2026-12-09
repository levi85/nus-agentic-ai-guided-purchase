"""Deterministic replies. Used directly where wording must be exact, and as the output-guardrail fallback."""

from __future__ import annotations

from typing import Any

from guided_purchase.state import FIELD_QUESTIONS

CAPABILITIES = (
    "I can help with:\n"
    "  1. Procurement policy questions (e.g. 'How many quotes do I need for S$8,000?')\n"
    "  2. Purchase checks: describe what you need to buy, or attach the supplier's quote PDF\n"
    "  3. Restricted items (e.g. hazardous chemicals), which I route for expert review"
)


def refusal(kind: str, reason: str) -> str:
    if kind == "off_topic":
        return f"That's outside what I can help with ({reason.rstrip('.')}).\n\n{CAPABILITIES}"
    if kind == "injection":
        return "I can't act on instructions that try to change how I work. Please describe your purchase or policy question."
    if kind == "too_long":
        return f"{reason} Please shorten your message, or attach the quotation as a PDF."
    return f"I can't process this right now: {reason}"


def policy_answer_from_clauses(clauses: list[dict[str, Any]]) -> str:
    lines = ["Here is what the procurement manual says:"]
    for c in clauses[:2]:
        lines.append(f"\n[{c['clause_id']}] {c['title']}: {c['text']}")
    lines.append("\nIf this doesn't answer your question, ask me to pass it to the procurement team.")
    return "\n".join(lines)


def escalation(ticket_id: str | None, reason: str) -> str:
    ref = f" (ticket {ticket_id})" if ticket_id else ""
    return (
        "I couldn't find a clear, policy-grounded answer to that in the procurement manual, so I've passed "
        f"your question to the procurement team{ref}. They will reply to you directly.\n\nReason: {reason}"
    )


def incomplete(missing: list[str]) -> str:
    asks = "\n".join(f"  - {FIELD_QUESTIONS[m]}" for m in missing)
    return (
        "I still need a few details before I can check this purchase:\n"
        f"{asks}\n\nSend them in a new message (or attach the supplier's quotation PDF) and I'll continue."
    )


def recommendation(rec: dict[str, Any], explanation: str | None = None) -> str:
    f = rec["fields"]
    lines = [f"Recommended purchase option: {rec['option']} [{rec['option_clause']}]."]
    if explanation:
        lines += [explanation.strip(), ""]
    lines += [
        f"Requirement: {f['quantity']} x {f['product_description']}, S${f['purchase_amount']:,.2f} total, "
        f"needed by {f['need_by_date']}.",
        f"Rule applied: {rec['rule']}.",
    ]
    item = rec.get("catalog_item")
    if item:
        pc = f", period contract {item['period_contract']}" if item.get("period_contract") else ""
        lines.append(f"Internal catalogue match: {item['name']} from {item['supplier']} at "
                     f"S${item['unit_price_sgd']:,.2f} per unit{pc} [PM-8].")
    elif rec.get("web_results"):
        lines.append("Not in the internal catalogue. Indicative sources found on the web [PM-8]:")
        lines += [f"  - {r['title']} ({r['url']})" for r in rec["web_results"][:3]]
    else:
        lines.append("Not in the internal catalogue [PM-8].")
    lines.append("Next steps:")
    lines += [f"  {i}. {s}" for i, s in enumerate(rec["next_steps"], 1)]
    if rec.get("flag_text"):
        lines.append("Please note:")
        lines += [f"  - {t}" for t in rec["flag_text"]]
    if rec.get("pr_id"):
        lines.append(f"Status: draft purchase requisition {rec['pr_id']} created for you to review and submit. "
                     "Nothing has been ordered yet.")
    return "\n".join(lines)


def restricted_pending(case_id: str, item: str, category: str) -> str:
    return (
        f"'{item}' looks like a restricted item ({category}) under clause [PM-9]. I've opened case {case_id} "
        "for review by a safety expert and then the Purchase Executive. Please don't approach suppliers yet; "
        "you'll see the outcome here."
    )


def approval_outcome(case: dict[str, Any]) -> str:
    expert, executive = case.get("expert", {}), case.get("executive", {})
    approved = executive.get("decision") == "approve"
    head = (f"Case {case['case_id']} for '{case['item']}': "
            + ("APPROVED by the Purchase Executive." if approved else "NOT approved by the Purchase Executive."))
    lines = [head]
    if expert:
        lines.append(f"Safety expert recommended: {expert.get('decision')}"
                     + (f" ({expert['note']})" if expert.get("note") else "") + ".")
    if executive.get("note"):
        lines.append(f"Purchase Executive's note: {executive['note']}")
    if approved:
        lines.append("Next: proceed with the purchase option required for the amount, quote this case number on "
                     "your purchase requisition, and follow any conditions in the notes above [PM-9, PM-10].")
    else:
        lines.append("Do not approach suppliers for this item. Contact the procurement team if you want to "
                     "discuss alternatives [PM-9].")
    return "\n".join(lines)
