"""Purchase-option rules and the restricted-item screen: pure Python, no models."""

from datetime import date

import pytest

from guided_purchase import rag
from guided_purchase.policy.restricted import find_restricted
from guided_purchase.policy.rules import THRESHOLDS, decide_option, next_steps
from guided_purchase.state import PurchaseFields, PurchaseOption

TODAY = date(2026, 12, 9)


@pytest.mark.parametrize("amount, expected", [
    (0, PurchaseOption.SMALL_VALUE_PURCHASE),
    (10_000, PurchaseOption.SMALL_VALUE_PURCHASE),
    (10_000.01, PurchaseOption.PERIOD_CONTRACT),
    (100_000, PurchaseOption.PERIOD_CONTRACT),
    (100_000.01, PurchaseOption.TENDER),
    (2_500_000, PurchaseOption.TENDER),
])
def test_threshold_boundaries(amount, expected):
    assert decide_option(amount, today=TODAY).option is expected


def test_thresholds_agree_with_manual():
    clauses = rag.load_clauses()
    for upper, option, clause_id in THRESHOLDS:
        assert option.value.lower() in clauses[clause_id]["title"].lower()
    assert "S$10,000" in clauses["PM-2"]["text"] and "S$100,000" in clauses["PM-3"]["text"]


def test_near_threshold_flag():
    assert "near_threshold" in decide_option(9_500, today=TODAY).flags
    assert "near_threshold" not in decide_option(5_000, today=TODAY).flags


def test_need_by_date_flags():
    assert "need_by_too_soon" in decide_option(150_000, "2027-01-05", today=TODAY).flags  # tender needs ~8 weeks
    assert "need_by_in_past" in decide_option(500, "2026-11-01", today=TODAY).flags
    assert decide_option(500, "2027-06-01", today=TODAY).flags == []


def test_unknown_amount_is_tender():
    d = decide_option(None, today=TODAY)
    assert d.option is PurchaseOption.TENDER and "amount_unknown" in d.flags


def test_next_steps_use_period_contract_reference():
    item = {"supplier": "Lion City IT", "period_contract": "PC-IT-2026-01"}
    steps = next_steps(PurchaseOption.PERIOD_CONTRACT, item)
    assert "PC-IT-2026-01" in steps[0]
    assert "Invitation to Quote" in next_steps(PurchaseOption.PERIOD_CONTRACT, None)[0]


@pytest.mark.parametrize("text, category", [
    ("2 x 500 g sodium azide", "hazardous or controlled chemicals"),
    ("Biochemical reagent kit for the lab", "biological agents and biochemicals"),
    ("class 4 laser for the optics lab", "high-power lasers"),
])
def test_restricted_terms(text, category):
    match = find_restricted(text)
    assert match is not None and match.category == category


@pytest.mark.parametrize("text", ["20 laptops", "glue gun for the craft room", "gunmetal grey chairs", "toxicology textbook"])
def test_not_restricted(text):
    assert find_restricted(text) is None


@pytest.mark.parametrize("text, amounts", [
    ("How many quotes for S$8,000?", [8000.0]),
    ("Who approves a $50k purchase?", [50000.0]),
    ("Budget is SGD 1.2m", [1_200_000.0]),
    ("20 laptops", []),
])
def test_amounts_in_text(text, amounts):
    from guided_purchase.policy.rules import amounts_in_text

    assert amounts_in_text(text) == amounts


def test_fields_missing_and_merge():
    f = PurchaseFields(product_description="laptop", quantity=20)
    assert f.missing() == ["purchase_amount", "need_by_date"]
    merged = f.merged_with(PurchaseFields(purchase_amount=35_970, need_by_date="2027-03-31"))
    assert merged.missing() == [] and merged.quantity == 20
