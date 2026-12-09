import pytest

from guided_purchase.config import settings
from guided_purchase.pdf import parse_quote
from guided_purchase.tools import ToolError, call_mcp

EXPECTED = {
    "quote_laptops_period_contract.pdf": (35_970.00, "Lion City IT Supplies Pte Ltd"),
    "quote_office_chairs_svp.pdf": (4_970.40, "Kampong Office Furniture"),
    "quote_acoustic_panels_web_fallback.pdf": (4_142.00, "Quiet Spaces Interiors LLP"),
    "quote_lab_reagents_restricted.pdf": (915.60, "Science Park Lab Supplies"),
    "quote_data_centre_tender.pdf": (175_272.00, "Merlion Systems Integration"),
}


@pytest.mark.parametrize("name", EXPECTED)
def test_sample_quotes_parse(name):
    detected = parse_quote(settings.samples_dir / name)["detected"]
    assert (detected["total_amount"], detected["supplier"]) == EXPECTED[name]


async def test_mcp_parse_quote_in_memory(fake_llm):
    result = await call_mcp("parse_quote_pdf", path=str(settings.samples_dir / "quote_office_chairs_svp.pdf"))
    assert result["detected"]["total_amount"] == 4_970.40


async def test_mcp_refuses_files_outside_allowed_folders(fake_llm, tmp_path):
    outside = tmp_path / "secret.pdf"
    outside.write_bytes(b"%PDF-1.4")
    with pytest.raises(ToolError):
        await call_mcp("parse_quote_pdf", path=str(outside))


async def test_mcp_case_lifecycle(fake_llm):
    case = await call_mcp("open_restricted_case", thread_id="t", item="sodium azide", category="chemicals",
                          reason="test", matched_terms=["sodium azide"])
    assert case["status"] == "awaiting_expert"
    step = await call_mcp("record_approval_decision", case_id=case["case_id"], stage="expert", decision="approve")
    assert step["status"] == "awaiting_executive"
    final = await call_mcp("record_approval_decision", case_id=case["case_id"], stage="executive", decision="reject")
    assert final["status"] == "rejected"
