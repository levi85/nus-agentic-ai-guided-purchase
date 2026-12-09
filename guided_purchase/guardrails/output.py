"""Output guardrails: the advice must match the rule-based decision and must not leak PII."""

from __future__ import annotations

import re

from guided_purchase.state import ModeDecision

PII_PATTERNS = {
    "NRIC": re.compile(r"\b[STFGM]\d{7}[A-Z]\b", re.IGNORECASE),
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "PHONE": re.compile(r"(?<!\d)(?:\+65[ -]?)?[689]\d{3}[ -]?\d{4}(?!\d)"),
}
OVERCLAIMS = [
    r"\b(contract|tender) (has been|is) awarded\b",
    r"\bpurchase order (has been|is) (issued|raised)\b",
    r"\bpayment (has been|is) (made|released)\b",
]


def redact_pii(text: str) -> str:
    for label, pattern in PII_PATTERNS.items():
        text = pattern.sub(f"[{label} REDACTED]", text)
    return text


def problems(text: str, decision: ModeDecision) -> list[str]:
    found = []
    if decision.mode.value.lower() not in text.lower():
        found.append(f"advice does not name the decided mode '{decision.mode.value}'")
    other_modes = {"small value purchase", "quotation", "tender", "limited procurement"} - {decision.mode.value.lower()}
    if re.search(rf"\b(use|recommend|proceed with) (a |an )?({'|'.join(other_modes)})\b", text.lower()):
        found.append("advice recommends a different mode than the decision")
    found += [f"overclaim: {p}" for p in OVERCLAIMS if re.search(p, text.lower())]
    return found


def template_advice(decision: ModeDecision) -> str:
    value = f"S${decision.est_total_sgd:,.2f}" if decision.est_total_sgd is not None else "unknown"
    lines = [
        f"Recommended procurement mode: {decision.mode.value}.",
        f"Estimated value: {value} ({decision.value_basis}).",
        f"Rule applied: {decision.threshold_rule}.",
        f"Policy sections: {', '.join(decision.policy_citations)}.",
    ]
    if decision.flags:
        lines.append(f"Flags for attention: {', '.join(decision.flags)}.")
    if decision.requires_approval:
        lines.append("This route needs approving-authority sign-off before you approach suppliers.")
    lines.append("This is guidance only; no purchase has been made.")
    return "\n".join(lines)


def check_output(text: str, decision: ModeDecision) -> tuple[str, list[str]]:
    """Return safe advice text and the problems found. Falls back to a template on any problem."""
    issues = problems(text, decision)
    safe = template_advice(decision) if issues else text
    return redact_pii(safe), issues
