"""Output guardrail: grounding, PII, policy compliance and tone.

Any problem in an LLM-written draft replaces it with the deterministic template for that outcome,
so the employee always gets an answer that matches what Python decided.
"""

from __future__ import annotations

import re

from guided_purchase.guardrails.input import redact_pii
from guided_purchase.state import PurchaseOption

CITATION = re.compile(r"\b(PM-\d+)\b")
OVERCLAIMS = [
    r"\b(order|purchase order|po) (has been|is|was) (placed|issued|raised|sent)\b",
    r"\bpayment (has been|is|was) (made|released|processed)\b",
    r"\b(contract|tender|quotation) (has been|is|was) awarded\b",
    r"\bi (have|'ve) (ordered|purchased|bought|paid)\b",
]
APPROVAL_CLAIM = re.compile(r"\b(request|purchase|item|case|it) (is|has been|was) (approved|cleared)\b")
TONE = [
    re.compile(r"\b(stupid|idiot|dumb|obviously|just google)\b", re.I),
    re.compile(r"!{2,}"),
    re.compile(r"\b[A-Z]{6,}(?:\s+[A-Z]{6,}){2,}\b"),  # shouting
]


NEGATION = re.compile(r"\b(no|not|nothing|never|neither|nor|yet to)\b")


def citations(text: str) -> set[str]:
    return set(CITATION.findall(text))


def _asserted(pattern: str | re.Pattern[str], text: str) -> bool:
    """True if the pattern occurs WITHOUT a negation just before it ("no purchase order has been raised")."""
    for m in re.finditer(pattern, text):
        if not NEGATION.search(text[max(0, m.start() - 25):m.start()]):
            return True
    return False


def check(text: str, *, allowed_clauses: set[str], option: str | None = None,
          require_citation: bool = True, approval_granted: bool = True) -> list[str]:
    """Return the problems found in a draft (empty list = safe to send as written)."""
    issues: list[str] = []
    lowered = text.lower()
    if not text.strip():
        return ["empty draft"]

    cited = citations(text)
    if require_citation and not cited:
        issues.append("grounding: no policy clause cited")
    if cited - allowed_clauses:
        issues.append(f"grounding: cites clauses not in evidence {sorted(cited - allowed_clauses)}")

    if option:
        if option.lower() not in lowered:
            issues.append(f"compliance: does not name the decided option '{option}'")
        others = [o.value.lower() for o in PurchaseOption if o.value != option]
        alt = "|".join(others)
        if re.search(rf"\b(use|recommend|go with|proceed with|should be) (a |an |the )?({alt})\b", lowered) or \
                re.search(rf"\bpurchase option:?\s*(is\s*)?(a |an |the )?({alt})\b", lowered):
            issues.append("compliance: recommends a different purchase option than the rules decided")

    issues += [f"compliance: overclaim '{p}'" for p in OVERCLAIMS if _asserted(p, lowered)]
    if not approval_granted and _asserted(APPROVAL_CLAIM, lowered):
        issues.append("compliance: claims an approval that has not been given")
    issues += [f"tone: matched {p.pattern}" for p in TONE if p.search(text)]
    return issues


def finalize(draft: str, fallback: str, **kwargs) -> tuple[str, list[str]]:
    """Use the draft if it passes, otherwise the template. PII is redacted either way."""
    issues = check(draft, **kwargs)
    text = fallback if issues else draft
    return redact_pii(text)[0], issues
