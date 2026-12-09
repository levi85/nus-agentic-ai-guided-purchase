"""Domain types and the shared graph state."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, field_validator


class Intent(StrEnum):
    POLICY_QUESTION = "policy_question"
    PURCHASE_REQUEST = "purchase_request"
    RESTRICTED_ITEM = "restricted_item"


class PurchaseOption(StrEnum):
    SMALL_VALUE_PURCHASE = "Small Value Purchase"
    PERIOD_CONTRACT = "Period Contract"
    TENDER = "Tender"


class Outcome(StrEnum):
    REFUSAL = "refusal"
    POLICY_ANSWER = "policy_answer"
    ESCALATION = "escalation"
    PURCHASE_RECOMMENDATION = "purchase_recommendation"
    INCOMPLETE = "incomplete"
    APPROVAL_OUTCOME = "approval_outcome"


REQUIRED_FIELDS = ("purchase_amount", "product_description", "quantity", "need_by_date")

FIELD_QUESTIONS = {
    "purchase_amount": "What is the total purchase amount in S$ (including GST, delivery and all units)?",
    "product_description": "What exactly do you need to buy?",
    "quantity": "How many units do you need?",
    "need_by_date": "By what date do you need it?",
}


class PurchaseFields(BaseModel):
    """The requirement the Purchase Check branch must complete before matching a purchase option."""

    purchase_amount: float | None = Field(None, ge=0, description="Total amount in SGD for the whole requirement.")
    product_description: str | None = Field(None, description="Short description of the goods or services.")
    quantity: int | None = Field(None, ge=1, description="Number of units.")
    need_by_date: str | None = Field(None, description="ISO date YYYY-MM-DD by which the item is needed.")
    supplier: str | None = Field(None, description="Supplier named on the quotation, if any.")

    @field_validator("need_by_date")
    @classmethod
    def _iso_date(cls, value: str | None) -> str | None:
        if value in (None, ""):
            return None
        return date.fromisoformat(str(value)[:10]).isoformat()

    def missing(self) -> list[str]:
        return [name for name in REQUIRED_FIELDS if getattr(self, name) in (None, "")]

    def merged_with(self, newer: "PurchaseFields") -> "PurchaseFields":
        """Later observations fill gaps and correct earlier values; None never erases a known value."""
        updates = {k: v for k, v in newer.model_dump().items() if v not in (None, "")}
        return self.model_copy(update=updates)


class AgentState(TypedDict, total=False):
    # Conversation and per-turn input
    messages: Annotated[list[AnyMessage], add_messages]
    attachments: list[str]  # quote PDF paths supplied this turn (inputs; replaced every turn)
    turn_start: int  # index in messages where this turn's first human message sits

    # Input guardrail and router
    guardrail: dict[str, Any]  # {status: pass|blocked, reason, pii: [...]}
    intent: str
    route_reason: str

    # Branch 1: Policy Q&A
    policy: dict[str, Any]  # {question, clauses, answer, grounded, grounding_reason}

    # Branch 2: Purchase Check (ReAct)
    fields: dict[str, Any]
    field_sources: dict[str, str]
    parsed_attachments: list[str]
    observation: dict[str, Any]  # newest observation waiting to be read by `observe`
    next_action: dict[str, Any]  # chosen by `think`
    react_steps: list[dict[str, Any]]  # Thought / Action / Observation trace for the UI and evals
    react_rounds: int
    option: dict[str, Any]
    catalog: dict[str, Any]
    web: dict[str, Any]
    recommendation: dict[str, Any]

    # Branch 3: Restricted items
    restricted: dict[str, Any]
    reviews: dict[str, Any]  # {"expert": {...}, "executive": {...}}

    # Response
    outcome: str
    draft: str
    final: str
    output_issues: list[str]
    escalation: dict[str, Any]


class TurnInput(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    attachments: list[str]


ResumeKind = Literal["ask_employee", "expert_review", "executive_decision"]
