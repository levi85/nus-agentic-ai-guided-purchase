"""Internal price catalogue (SQLite) used to estimate procurement value.

Query pattern follows m3_src1_tool_db: parameterised LIKE with ESCAPE.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from langchain_core.tools import tool

from guided_purchase.config import settings

# (name, category, description, unit_price_sgd)
SEED_ITEMS: list[tuple[str, str, str, float]] = [
    ("Wireless Mouse", "goods", "2.4 GHz wireless mouse", 24.90),
    ("Bluetooth Keyboard", "goods", "Compact Bluetooth keyboard", 45.90),
    ("Laptop Standard", "goods", "14-inch business laptop, 16GB RAM", 1_650.00),
    ("Laptop Performance", "goods", "16-inch performance laptop, 32GB RAM", 2_900.00),
    ("Monitor 27-inch", "goods", "27-inch QHD office monitor", 420.00),
    ("Office Chair Ergonomic", "goods", "Ergonomic office chair with lumbar support", 380.00),
    ("Standing Desk", "goods", "Electric height-adjustable desk", 750.00),
    ("Rack Server", "goods", "2U rack server, dual CPU, 256GB RAM", 18_500.00),
    ("Network Switch 48-port", "goods", "Managed 48-port gigabit network switch", 3_200.00),
    ("Office Cleaning Service", "services", "Monthly office cleaning service per floor", 2_400.00),
    ("IT Support Retainer", "services", "Monthly IT helpdesk support retainer", 6_500.00),
    ("Cybersecurity Assessment", "services", "One-off penetration test and security assessment", 28_000.00),
    ("Office Renovation", "works", "Renovation works per 100 sqm office area", 85_000.00),
]

STOPWORDS = {"for", "and", "the", "with", "new", "staff", "our", "need", "buy", "units", "unit"}


def connect(path: Path | None = None) -> sqlite3.Connection:
    """Open the catalogue, creating and seeding it on first use."""
    path = path or settings.catalog_db
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS items (item_id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, "
        "category TEXT NOT NULL, description TEXT NOT NULL, unit_price_cents INTEGER NOT NULL)"
    )
    conn.executemany(
        "INSERT OR IGNORE INTO items (name, category, description, unit_price_cents) VALUES (?, ?, ?, ?)",
        [(n, c, d, round(p * 100)) for n, c, d, p in SEED_ITEMS],
    )
    conn.commit()
    return conn


def _keywords(query: str) -> list[str]:
    words = re.findall(r"[a-z0-9-]+", query.lower())
    return [w.rstrip("s") if len(w) > 4 else w for w in words if len(w) >= 3 and w not in STOPWORDS]


def _escape(term: str) -> str:
    return term.replace("!", "!!").replace("%", "!%").replace("_", "!_")


def search_items(query: str, limit: int = 5) -> list[dict]:
    keywords = _keywords(query)
    if not keywords:
        return []
    clause = " OR ".join(["(name LIKE ? ESCAPE '!' OR description LIKE ? ESCAPE '!')"] * len(keywords))
    params = [p for k in keywords for p in (f"%{_escape(k)}%",) * 2]
    with connect() as conn:
        rows = conn.execute(
            f"SELECT item_id, name, category, description, unit_price_cents FROM items WHERE {clause}",
            params,
        ).fetchall()

    def score(row) -> int:
        text = f"{row[1]} {row[3]}".lower()
        return sum(k in text for k in keywords)

    rows.sort(key=lambda r: (-score(r), r[4]))
    return [
        {"item_id": r[0], "name": r[1], "category": r[2], "description": r[3], "unit_price_sgd": r[4] / 100}
        for r in rows[:limit]
    ]


@tool
def search_catalog(query: str) -> str:
    """Search the internal price catalogue. Pass a short product or service phrase, e.g. 'laptop'."""
    return json.dumps({"query": query, "items": search_items(query)})
