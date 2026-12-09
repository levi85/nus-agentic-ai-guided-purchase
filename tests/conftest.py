"""Shared fixtures. Tests never need Ollama: models and embeddings are replaced with deterministic fakes."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from guided_purchase import llm, rag
from guided_purchase.config import settings
from guided_purchase.guardrails.input import ScopeVerdict
from guided_purchase.nodes.entry import RouteDecision
from guided_purchase.nodes.policy_qa import GroundingVerdict
from guided_purchase.nodes.purchase import Extraction
from guided_purchase.state import Intent

PRODUCTS = ["laptop", "chair", "acoustic wall panel", "sodium azide", "rack server", "printer", "monitor"]


def fake_extract(text: str) -> Extraction:
    lowered = text.lower()
    is_pdf = "quotation pdf" in lowered
    product = next((p for p in PRODUCTS if p in lowered), None)
    if is_pdf:
        rows = re.findall(r"\n(\w[^\n]*?)\s(\d{1,4})\s[\d,]+\.\d{2}\s[\d,]+\.\d{2}", text)
        qty = int(rows[0][1]) if rows else None
        product = rows[0][0].strip() if rows else product
        return Extraction(product_description=product, quantity=qty, unit_price=None, purchase_amount=None,
                          need_by_date=None, supplier=None)
    amount = re.search(r"s\$\s?([\d,]+(?:\.\d+)?)", lowered)
    qty = re.search(r"(?<![\d,.$])\b(\d{1,4})\s*(?:x\s|units?\b|pcs\b|(?:[a-z-]+\s+){0,3}[a-z]+s\b)", lowered)
    answer_qty = re.fullmatch(r".*answered:\s*(\d{1,4})\s*", lowered, re.S)
    date = re.search(r"\b(20\d\d-\d\d-\d\d)\b", lowered)
    return Extraction(
        product_description=product,
        quantity=int(qty.group(1)) if qty else (int(answer_qty.group(1)) if answer_qty else None),
        unit_price=None,
        purchase_amount=float(amount.group(1).replace(",", "")) if amount else None,
        need_by_date=date.group(1) if date else None,
        supplier=None,
    )


@dataclass
class FakeLLM:
    in_scope: bool = True
    intent: Intent | None = None  # None -> guess from keywords
    grounded: bool = True
    policy_answer: str = "You need one written quotation for a purchase up to S$10,000 [PM-2]."
    recommendation: str | None = None  # None -> template
    calls: list[str] = field(default_factory=list)

    async def structured(self, schema, system: str, user: str, role: str = "chat"):
        self.calls.append(schema.__name__)
        if schema is ScopeVerdict:
            return ScopeVerdict(in_scope=self.in_scope, reason="procurement" if self.in_scope else "small talk")
        if schema is RouteDecision:
            intent = self.intent
            if intent is None:  # questions are policy questions, everything else is a purchase
                message = user.split("<<<", 1)[-1].split(">>>", 1)[0].strip()
                intent = Intent.POLICY_QUESTION if message.endswith("?") else Intent.PURCHASE_REQUEST
            return RouteDecision(intent=intent, reason="fake router")
        if schema is Extraction:
            return fake_extract(user)
        if schema is GroundingVerdict:
            return GroundingVerdict(grounded=self.grounded, reason="" if self.grounded else "claims not in clauses")
        raise AssertionError(f"unexpected schema {schema}")

    async def generate(self, system: str, user: str, role: str = "chat", temperature: float = 0.2):
        self.calls.append("generate")
        if "procurement manual" in system:
            return self.policy_answer
        return self.recommendation

    async def choose_tool(self, system: str, user: str, tools) -> AIMessage | None:
        self.calls.append("choose_tool")
        return None  # exercise the deterministic fallback; the model path is covered by evals


def _keyword_policy(query: str, k: int = 4) -> list[dict[str, Any]]:
    words = rag.keywords(query)
    scored = []
    for clause in rag.load_clauses().values():
        overlap = len(words & rag.keywords(f"{clause['title']} {clause['text']}"))
        scored.append((overlap, clause))
    scored.sort(key=lambda x: -x[0])
    return [{**c, "relevance": min(0.4 + 0.1 * s, 0.95)} for s, c in scored[:k]]


def _keyword_catalog(query: str, k: int = 5, period_contract_only: bool = False) -> list[dict[str, Any]]:
    words = rag.keywords(query)
    hits = []
    for item in rag.load_catalog():
        if period_contract_only and not item.get("period_contract"):
            continue
        text = f"{item['name']} {item['description']} {' '.join(item.get('tags', []))}"
        overlap = sorted(words & rag.keywords(text))
        hits.append({**item, "relevance": 0.8 if overlap else 0.3, "keyword_overlap": overlap})
    hits.sort(key=lambda h: -len(h["keyword_overlap"]))
    return hits[:k]


@pytest.fixture
def fake_llm(monkeypatch, tmp_path) -> FakeLLM:
    fake = FakeLLM()
    monkeypatch.setattr(llm, "structured", fake.structured)
    monkeypatch.setattr(llm, "generate", fake.generate)
    monkeypatch.setattr(llm, "choose_tool", fake.choose_tool)
    monkeypatch.setattr(rag, "search_policy", _keyword_policy)
    monkeypatch.setattr(rag, "search_catalog", _keyword_catalog)
    monkeypatch.setattr(settings, "state_dir", tmp_path / "var")
    monkeypatch.setattr(settings, "mcp_url", "")
    monkeypatch.setattr(settings, "tavily_api_key", "")
    return fake
