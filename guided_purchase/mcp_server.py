"""FastMCP server: PDF, policy, purchase-requisition (PR) and approval tools.

By default the agent talks to this server in-process (FastMCP in-memory transport), so nothing extra
needs to run. To run it as a separate service over Streamable HTTP:

    guided-purchase mcp --port 8765          # then set MCP_SERVER_URL=http://127.0.0.1:8765/mcp
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastmcp import FastMCP
from mcp.types import ToolAnnotations

from guided_purchase import rag, records
from guided_purchase.config import settings
from guided_purchase.pdf import parse_quote

mcp = FastMCP(
    "purchase-guide-tools",
    instructions="Tools for the Purchase Guide Agent: parse quotation PDFs, look up policy clauses, "
    "create draft purchase requisitions, and manage restricted-item approval cases.",
)
READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)


def _allowed_pdf(path: str) -> Path:
    """Only files in the uploads folder or the bundled samples may be read: no arbitrary file access."""
    resolved = Path(path).expanduser().resolve()
    roots = [settings.uploads_dir.resolve(), settings.samples_dir.resolve()]
    if not any(resolved.is_relative_to(root) for root in roots):
        raise ValueError("path is outside the uploads and samples folders")
    if resolved.suffix.lower() != ".pdf" or not resolved.is_file():
        raise ValueError("not an existing .pdf file")
    return resolved


@mcp.tool(annotations=READ_ONLY)
def parse_quote_pdf(path: str) -> dict[str, Any]:
    """Extract text and detected totals (grand total, subtotal, GST, supplier) from a supplier quotation PDF."""
    return parse_quote(_allowed_pdf(path))


@mcp.tool(annotations=READ_ONLY)
def lookup_policy_clauses(clause_ids: list[str]) -> dict[str, Any]:
    """Return the full text of procurement-manual clauses by id, e.g. ["PM-2", "PM-5"]."""
    return {"clauses": rag.get_clauses(clause_ids)}


@mcp.tool(annotations=READ_ONLY)
def search_policy(query: str, k: int = 4) -> dict[str, Any]:
    """Semantic search over the procurement manual."""
    return {"clauses": rag.search_policy(query, k=k)}


@mcp.tool(annotations=WRITE)
def create_purchase_request(
    thread_id: str,
    purchase_option: str,
    product_description: str,
    quantity: int,
    purchase_amount: float,
    need_by_date: str,
    supplier: str | None = None,
    catalog_item_id: str | None = None,
    period_contract: str | None = None,
) -> dict[str, Any]:
    """Create a DRAFT purchase requisition for the employee to review and submit. Nothing is ordered."""
    data = {k: v for k, v in locals().items() if k not in {"thread_id", "purchase_option"}}
    return records.create_purchase_request(thread_id, purchase_option, data)


@mcp.tool(annotations=WRITE)
def open_restricted_case(thread_id: str, item: str, category: str, reason: str,
                         matched_terms: list[str] | None = None) -> dict[str, Any]:
    """Open a restricted-item review case (PM-9). Status starts at awaiting_expert."""
    return records.open_case(thread_id, item, category, reason, {"matched_terms": matched_terms or []})


@mcp.tool(annotations=WRITE)
def record_approval_decision(case_id: str, stage: Literal["expert", "executive"],
                             decision: Literal["approve", "reject"], note: str = "",
                             reviewer: str = "") -> dict[str, Any]:
    """Record the safety expert's recommendation or the Purchase Executive's final decision on a case."""
    return records.record_review(case_id, stage, decision, note, reviewer)


@mcp.tool(annotations=READ_ONLY)
def get_case(case_id: str) -> dict[str, Any]:
    """Fetch a restricted-item case with its review history."""
    return records.get_case(case_id) or {"error": f"unknown case {case_id}"}


@mcp.tool(annotations=WRITE)
def create_escalation(thread_id: str, question: str, reason: str) -> dict[str, Any]:
    """Hand a question the agent could not answer from policy to procurement staff."""
    return records.create_escalation(thread_id, question, reason)


def run_http(host: str = "127.0.0.1", port: int = 8765) -> None:
    mcp.run(transport="http", host=host, port=port)


if __name__ == "__main__":
    run_http()
