"""Pure purchase-option rules. The LLM never chooses the option; this module does.

Design rule: the LLM extracts and explains, Python decides. Thresholds are ILLUSTRATIVE and must agree
with clauses PM-2..PM-4 in data/policy/procurement_manual.md (tests/test_rules.py pins the boundaries).
"""

from __future__ import annotations

import math
import re
from datetime import date, timedelta

from pydantic import BaseModel, Field

from guided_purchase.state import PurchaseOption

# (upper bound inclusive in SGD, option, governing clause)
THRESHOLDS: list[tuple[float, PurchaseOption, str]] = [
    (10_000, PurchaseOption.SMALL_VALUE_PURCHASE, "PM-2"),
    (100_000, PurchaseOption.PERIOD_CONTRACT, "PM-3"),
    (math.inf, PurchaseOption.TENDER, "PM-4"),
]
ESTIMATE_CLAUSE = "PM-5"
GST_RATE = 0.09  # purchase amounts include GST (PM-5); catalogue prices exclude it
NEAR_THRESHOLD_RATIO = 0.9  # within 10% below a boundary -> remind about PM-5 / PM-6

# Typical calendar days from starting the option to having the goods (from PM-2..PM-4).
LEAD_TIME_DAYS = {
    PurchaseOption.SMALL_VALUE_PURCHASE: 7,
    PurchaseOption.PERIOD_CONTRACT: 14,
    PurchaseOption.TENDER: 56,
}


class OptionDecision(BaseModel):
    option: PurchaseOption
    purchase_amount: float | None
    rule: str
    clause_ids: list[str]
    flags: list[str] = Field(default_factory=list)
    lead_time_days: int
    earliest_date: str


def option_for_amount(amount: float) -> tuple[PurchaseOption, str, str]:
    lower = 0.0
    for upper, option, clause in THRESHOLDS:
        if amount <= upper:
            band = "and above" if math.isinf(upper) else f"to S${upper:,.0f}"
            return option, clause, f"S${lower:,.0f} {band} -> {option.value} ({clause})"
        lower = upper
    raise AssertionError("THRESHOLDS must end with math.inf")


def decide_option(amount: float | None, need_by_date: str | None = None, today: date | None = None) -> OptionDecision:
    today = today or date.today()
    flags: list[str] = []
    if amount is None:
        option, clause = PurchaseOption.TENDER, "PM-4"
        rule = f"amount unknown -> treat as Tender until estimated ({ESTIMATE_CLAUSE})"
        flags.append("amount_unknown")
    else:
        option, clause, rule = option_for_amount(amount)
        for upper, _, _ in THRESHOLDS:
            if not math.isinf(upper) and upper * NEAR_THRESHOLD_RATIO <= amount <= upper:
                flags.append("near_threshold")

    lead = LEAD_TIME_DAYS[option]
    earliest = today + timedelta(days=lead)
    if need_by_date:
        need_by = date.fromisoformat(need_by_date)
        if need_by < today:
            flags.append("need_by_in_past")
        elif need_by < earliest:
            flags.append("need_by_too_soon")

    return OptionDecision(
        option=option,
        purchase_amount=None if amount is None else round(amount, 2),
        rule=rule,
        clause_ids=[clause, ESTIMATE_CLAUSE],
        flags=flags,
        lead_time_days=lead,
        earliest_date=earliest.isoformat(),
    )


_AMOUNT_IN_TEXT = re.compile(r"(?:S\$|SGD\s?|\$)\s?(\d[\d,]*(?:\.\d+)?)\s?(k|m|mil|million)?\b", re.IGNORECASE)
APPROVAL_CLAUSE = "PM-10"


def amounts_in_text(text: str) -> list[float]:
    """Dollar amounts mentioned in free text, e.g. 'S$8,000', '$50k', 'SGD 1.2m'."""
    found = []
    for number, suffix in _AMOUNT_IN_TEXT.findall(text or ""):
        value = float(number.replace(",", ""))
        value *= {"k": 1e3, "m": 1e6, "mil": 1e6, "million": 1e6}.get((suffix or "").lower(), 1)
        found.append(value)
    return found


def rule_facts(text: str) -> tuple[list[str], list[str]]:
    """Authoritative facts for amounts in a policy question, plus the clauses that back them."""
    facts, clauses = [], []
    for amount in amounts_in_text(text)[:3]:
        option, clause, rule = option_for_amount(amount)
        facts.append(f"For a purchase amount of S${amount:,.2f} the required purchase option is "
                     f"{option.value} [{clause}] (rule: {rule}).")
        clauses += [clause, APPROVAL_CLAUSE]
    return facts, list(dict.fromkeys(clauses))


FLAG_TEXT = {
    "near_threshold": "The amount is within 10% of a threshold. Re-check it includes GST, delivery and all units (PM-5), and do not split the requirement (PM-6).",
    "amount_unknown": "No reliable amount is available, so treat it as a Tender until a value is established (PM-5).",
    "need_by_in_past": "The need-by date is already in the past; please confirm the date.",
    "need_by_too_soon": "The need-by date is earlier than this option's typical lead time; plan early or discuss with the procurement team. Urgency does not change the option (PM-11).",
}


def next_steps(option: PurchaseOption, catalog_item: dict | None) -> list[str]:
    """Deterministic next steps per option, taken from the manual (the LLM only rephrases them)."""
    if option is PurchaseOption.SMALL_VALUE_PURCHASE:
        steps = [
            f"Buy from the catalogue supplier {catalog_item['supplier']} at the listed price (PM-2, PM-8)."
            if catalog_item else "Obtain one written quotation from a suitable supplier (PM-2, PM-7).",
            "Get approval from your reporting officer (PM-10).",
            "Pay by corporate card or purchase order (PM-2).",
        ]
    elif option is PurchaseOption.PERIOD_CONTRACT:
        if catalog_item and catalog_item.get("period_contract"):
            steps = [
                f"Raise a purchase requisition quoting period contract {catalog_item['period_contract']} "
                f"with {catalog_item['supplier']} at the contracted rate (PM-3).",
                "Get approval from your head of department (PM-10).",
                "Allow about 10 working days for delivery (PM-3).",
            ]
        else:
            steps = [
                "No period contract covers this item: invite at least three written quotations through an "
                "Invitation to Quote open for at least 7 working days (PM-3).",
                "Inform the procurement team so a new period contract can be considered (PM-3).",
                "Get approval from your head of department for the award (PM-10).",
            ]
    else:
        steps = [
            "Plan an open Invitation to Tender, open for at least 14 days (PM-4).",
            "Form a tender evaluation committee of at least three members (PM-4).",
            "Allow at least 8 weeks to award; the tender board approves the award (PM-4, PM-10).",
        ]
    steps.append("Keep the quotation, requisition and approvals with the procurement record (PM-15).")
    return steps
