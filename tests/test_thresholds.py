import pytest

from guided_purchase.policy.thresholds import decide_mode
from guided_purchase.state import ProcurementMode as M
from guided_purchase.state import PurchaseRequest


def req(**kw):
    return PurchaseRequest(item_description="laptop", quantity=1, **kw)


@pytest.mark.parametrize(
    ("total", "mode"),
    [(10_000, M.SMALL_VALUE_PURCHASE), (10_000.01, M.QUOTATION), (100_000, M.QUOTATION), (100_001, M.TENDER)],
)
def test_threshold_boundaries(total, mode):
    assert decide_mode(req(est_total_sgd=total)).mode is mode


def test_catalog_price_times_quantity():
    d = decide_mode(PurchaseRequest(item_description="laptop", quantity=20), catalog_unit_price=1_800)
    assert d.est_total_sgd == 36_000 and d.mode is M.QUOTATION


def test_officer_estimate_beats_catalog():
    d = decide_mode(req(est_total_sgd=5_000), catalog_unit_price=50_000)
    assert d.mode is M.SMALL_VALUE_PURCHASE


def test_split_purchase_uses_aggregate_and_needs_approval():
    d = decide_mode(req(est_total_sgd=9_000, prior_spend_same_item_12m_sgd=8_000))
    assert d.mode is M.QUOTATION
    assert "possible_split_purchase" in d.flags and d.requires_approval


def test_sole_source_above_svp_is_limited_procurement():
    d = decide_mode(req(est_total_sgd=50_000, sole_source_reason="proprietary spare parts"))
    assert d.mode is M.LIMITED_PROCUREMENT and d.requires_approval


def test_sole_source_below_svp_stays_svp():
    d = decide_mode(req(est_total_sgd=2_000, sole_source_reason="only vendor"))
    assert d.mode is M.SMALL_VALUE_PURCHASE and not d.requires_approval


def test_near_threshold_flag():
    assert "value_near_threshold" in decide_mode(req(est_total_sgd=9_500)).flags


def test_unknown_value_is_tender_with_approval():
    d = decide_mode(PurchaseRequest(item_description="consultancy"))
    assert d.mode is M.TENDER and d.requires_approval and "value_unknown" in d.flags
