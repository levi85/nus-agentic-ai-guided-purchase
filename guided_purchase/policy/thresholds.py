"""Pure procurement-mode rules. The LLM never chooses the mode; this module does.

Thresholds are ILLUSTRATIVE. Replace them with your organisation's procurement manual.
"""

from __future__ import annotations

import math

from guided_purchase.state import ModeDecision, ProcurementMode, PurchaseRequest

# (upper bound inclusive in SGD, mode, policy section that governs it)
THRESHOLDS: list[tuple[float, ProcurementMode, str]] = [
    (10_000, ProcurementMode.SMALL_VALUE_PURCHASE, "PM-2"),
    (100_000, ProcurementMode.QUOTATION, "PM-3"),
    (math.inf, ProcurementMode.TENDER, "PM-4"),
]
LIMITED_SECTION = "PM-5"
NEAR_THRESHOLD_RATIO = 0.9  # within 10% below a boundary


def mode_for_value(value: float) -> tuple[ProcurementMode, str, str]:
    lower = 0.0
    for upper, mode, section in THRESHOLDS:
        if value <= upper:
            bound = "and above" if math.isinf(upper) else f"to S${upper:,.0f}"
            return mode, section, f"S${lower:,.0f} {bound} -> {mode.value} ({section})"
        lower = upper
    raise AssertionError("THRESHOLDS must end with math.inf")


def estimate_total(request: PurchaseRequest, catalog_unit_price: float | None) -> tuple[float | None, str]:
    """Officer's own total wins, then their unit price, then the catalog price."""
    if request.est_total_sgd is not None:
        return request.est_total_sgd, "officer's total estimate"
    qty = request.quantity or 1
    if request.est_unit_price_sgd is not None:
        return request.est_unit_price_sgd * qty, f"officer's unit price x {qty}"
    if catalog_unit_price is not None:
        return catalog_unit_price * qty, f"catalog unit price S${catalog_unit_price:,.2f} x {qty}"
    return None, "no price available"


def decide_mode(request: PurchaseRequest, catalog_unit_price: float | None = None) -> ModeDecision:
    total, basis = estimate_total(request, catalog_unit_price)
    flags: list[str] = []

    if total is None:
        # Unknown value: advise the most rigorous route and force a human look.
        mode, section, rule = ProcurementMode.TENDER, "PM-4", "value unknown -> Tender until estimated (PM-6)"
        return ModeDecision(
            mode=mode, est_total_sgd=None, value_basis=basis, threshold_rule=rule,
            requires_approval=True, flags=["value_unknown"], policy_citations=[section, "PM-6"],
        )

    mode, section, rule = mode_for_value(total)
    citations = [section, "PM-6"]

    # Anti-splitting: judge the aggregated 12-month requirement, not this slice.
    if request.prior_spend_same_item_12m_sgd:
        aggregated = total + request.prior_spend_same_item_12m_sgd
        agg_mode, agg_section, agg_rule = mode_for_value(aggregated)
        if agg_mode != mode:
            flags.append("possible_split_purchase")
            mode, section = agg_mode, agg_section
            rule = f"aggregated 12-month value S${aggregated:,.0f}: {agg_rule}"
            citations = [agg_section, "PM-6", "PM-7"]

    for upper, _, _ in THRESHOLDS:
        if not math.isinf(upper) and upper * NEAR_THRESHOLD_RATIO <= total <= upper:
            flags.append("value_near_threshold")

    if request.sole_source_reason and mode is not ProcurementMode.SMALL_VALUE_PURCHASE:
        mode = ProcurementMode.LIMITED_PROCUREMENT
        rule = f"sole-source justification given above SVP limit -> Limited Procurement ({LIMITED_SECTION})"
        citations.append(LIMITED_SECTION)

    requires_approval = mode is ProcurementMode.LIMITED_PROCUREMENT or "possible_split_purchase" in flags
    return ModeDecision(
        mode=mode, est_total_sgd=round(total, 2), value_basis=basis, threshold_rule=rule,
        requires_approval=requires_approval, flags=flags, policy_citations=citations,
    )
