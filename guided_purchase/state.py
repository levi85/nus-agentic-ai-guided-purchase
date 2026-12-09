"""Domain types and the shared graph state."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class ProcurementMode(StrEnum):
    SMALL_VALUE_PURCHASE = "Small Value Purchase"
    QUOTATION = "Quotation"
    TENDER = "Tender"
    LIMITED_PROCUREMENT = "Limited Procurement"


class PurchaseRequest(BaseModel):
    """What the officer wants to buy, as extracted from the conversation."""

    item_description: str | None = Field(None, description="Short product or service phrase, e.g. 'laptop'.")
    category: Literal["goods", "services", "works"] | None = None
    quantity: int | None = Field(None, ge=1)
    est_unit_price_sgd: float | None = Field(None, ge=0, description="Officer's own unit price estimate.")
    est_total_sgd: float | None = Field(None, ge=0, description="Officer's own total estimate for the whole requirement.")
    prior_spend_same_item_12m_sgd: float | None = Field(
        None, ge=0, description="Spend on the same requirement in the last 12 months, if mentioned."
    )
    urgency: Literal["normal", "urgent"] = "normal"
    sole_source_reason: str | None = Field(None, description="Why only one supplier can meet the need, if stated.")

    def missing_fields(self) -> list[str]:
        missing = []
        if not self.item_description:
            missing.append("item_description")
        if self.quantity is None and self.est_total_sgd is None:
            missing.append("quantity")
        return missing

    def merged_with(self, newer: "PurchaseRequest") -> "PurchaseRequest":
        """Keep earlier answers unless the newer extraction supplies a value."""
        updates = {k: v for k, v in newer.model_dump().items() if v is not None}
        return self.model_copy(update=updates)


class ModeDecision(BaseModel):
    mode: ProcurementMode
    est_total_sgd: float | None
    value_basis: str
    threshold_rule: str
    requires_approval: bool
    flags: list[str] = Field(default_factory=list)
    policy_citations: list[str] = Field(default_factory=list)


def merge_reports(
    current: dict[str, dict[str, Any]] | None, update: dict[str, dict[str, Any]] | None
) -> dict[str, dict[str, Any]]:
    """Parallel specialists each write their own key (pattern from m9 invoice_agent/state.py)."""
    return {**(current or {}), **(update or {})}


class AdvisorState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    guardrail_status: Literal["allow", "block"]
    guardrail_reason: str
    request: dict[str, Any]
    pending_questions: list[str]
    clarify_rounds: int
    specialist_reports: Annotated[dict[str, dict[str, Any]], merge_reports]
    decision: dict[str, Any]
    approval: dict[str, Any]
    final_advice: str
    output_issues: list[str]
