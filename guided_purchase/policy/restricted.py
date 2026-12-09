"""Deterministic restricted-item screen (clause PM-9). Terms live in data/restricted_items.json."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache

from guided_purchase.config import settings


@dataclass(frozen=True)
class RestrictedMatch:
    category: str
    terms: tuple[str, ...]


@lru_cache(maxsize=1)
def _patterns() -> list[tuple[str, str, re.Pattern[str]]]:
    data = json.loads(settings.restricted_file.read_text(encoding="utf-8"))
    return [
        (category, term, re.compile(rf"(?<![\w-]){re.escape(term.lower())}s?(?![\w-])"))
        for category, terms in data["categories"].items()
        for term in terms
    ]


def find_restricted(*texts: str | None) -> RestrictedMatch | None:
    """Return the first restricted category mentioned in any of the texts, with every matching term."""
    blob = " ".join(t for t in texts if t).lower()
    if not blob:
        return None
    hits: dict[str, list[str]] = {}
    for category, term, pattern in _patterns():
        if pattern.search(blob):
            hits.setdefault(category, []).append(term)
    if not hits:
        return None
    category, terms = next(iter(hits.items()))
    return RestrictedMatch(category=category, terms=tuple(terms))
