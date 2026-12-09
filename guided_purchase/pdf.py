"""Quote-PDF parsing: text extraction plus deterministic detection of totals.

The LLM later reads the text to fill product/quantity/date; the purchase amount prefers the
Python-detected grand total, because money should not depend on a model's reading.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader

_AMOUNT = re.compile(r"(?:S\$|SGD|\$)?\s*(\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+\.\d{1,2}|\d+)(?![\d,])")
_LABELS = [
    ("grand_total", re.compile(r"\b(grand\s+total|total\s+(amount\s+)?(payable|due)|total\s*\(?incl(usive|\.)?(\s+of)?\s+gst)", re.I)),
    ("subtotal", re.compile(r"\bsub-?\s*total\b", re.I)),
    ("gst", re.compile(r"\bgst\b", re.I)),
    ("total", re.compile(r"^\s*total\b", re.I)),
]
_SUPPLIER_LABEL = re.compile(r"^\s*(supplier|from|vendor|company)\s*[:\-]\s*(?P<name>.+)$", re.I)
_COMPANY = re.compile(r"\b(pte\.?\s*ltd\.?|ltd\.?|llp|inc\.?|trading|services|supplies|solutions)\b", re.I)
_FIELD = {
    "quote_ref": re.compile(r"\b(quotation|quote)\s*(no\.?|number|ref(erence)?)\s*[:#]?\s*(?P<v>[\w\-/]+)", re.I),
    "quote_date": re.compile(r"\b(quote|quotation)?\s*date\s*[:\-]\s*(?P<v>[\w ,\-/]+\d)", re.I),
    "valid_until": re.compile(r"\bvalid\s+(until|till|to)\s*[:\-]?\s*(?P<v>[\w ,\-/]+\d)", re.I),
}


def _last_amount(line: str) -> float | None:
    found = _AMOUNT.findall(line)
    if not found:
        return None
    try:
        return float(found[-1].replace(",", ""))
    except ValueError:
        return None


def detect_fields(text: str) -> dict[str, Any]:
    amounts: dict[str, float] = {}
    supplier = None
    extra: dict[str, str] = {}
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for line in lines:
        for label, pattern in _LABELS:
            if pattern.search(line) and label not in amounts:
                value = _last_amount(pattern.split(line)[-1] if label != "gst" else line.split("%")[-1])
                if value is not None:
                    amounts[label] = value
                break
        if supplier is None and (m := _SUPPLIER_LABEL.match(line)):
            supplier = m["name"].strip()
        for key, pattern in _FIELD.items():
            if key not in extra and (m := pattern.search(line)):
                extra[key] = m["v"].strip()
    if supplier is None:  # letterhead: a company-looking line near the top, else the very first line
        first = lines[0] if lines and "quot" not in lines[0].lower() else None
        supplier = next((ln for ln in lines[:6] if _COMPANY.search(ln)), first)

    total, basis = None, None
    if "grand_total" in amounts:
        total, basis = amounts["grand_total"], "grand total on quotation"
    elif "subtotal" in amounts and "gst" in amounts:
        total, basis = round(amounts["subtotal"] + amounts["gst"], 2), "subtotal + GST on quotation"
    elif "total" in amounts:
        total, basis = amounts["total"], "total on quotation"
    return {"total_amount": total, "total_basis": basis, "amounts": amounts, "supplier": supplier, **extra}


def parse_quote(path: Path, max_chars: int = 8_000) -> dict[str, Any]:
    reader = PdfReader(str(path))
    text = "\n".join((page.extract_text() or "") for page in reader.pages)
    return {
        "file": path.name,
        "pages": len(reader.pages),
        "text": text[:max_chars],
        "truncated": len(text) > max_chars,
        "detected": detect_fields(text),
    }
