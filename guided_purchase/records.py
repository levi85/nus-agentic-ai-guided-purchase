"""Local system of record (SQLite): purchase requisitions, restricted-item cases, staff escalations.

Stands in for the agency's real PR / approval / ticketing systems. Only the MCP server writes here.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import Any

from guided_purchase.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS purchase_requests (
    id TEXT PRIMARY KEY, created_at TEXT, thread_id TEXT, status TEXT, purchase_option TEXT, data TEXT);
CREATE TABLE IF NOT EXISTS restricted_cases (
    id TEXT PRIMARY KEY, created_at TEXT, updated_at TEXT, thread_id TEXT, status TEXT,
    item TEXT, category TEXT, reason TEXT, data TEXT);
CREATE TABLE IF NOT EXISTS escalations (
    id TEXT PRIMARY KEY, created_at TEXT, thread_id TEXT, status TEXT, question TEXT, reason TEXT);
"""
PREFIX = {"purchase_requests": "PR", "restricted_cases": "RC", "escalations": "ESC"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.records_db)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def _next_id(conn: sqlite3.Connection, table: str) -> str:
    count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # table names are constants
    return f"{PREFIX[table]}-{count + 1:04d}"


def create_purchase_request(thread_id: str, purchase_option: str, data: dict[str, Any]) -> dict[str, Any]:
    with closing(_connect()) as conn, conn:
        pr_id = _next_id(conn, "purchase_requests")
        conn.execute("INSERT INTO purchase_requests VALUES (?,?,?,?,?,?)",
                     (pr_id, _now(), thread_id, "draft", purchase_option, json.dumps(data)))
    return {"pr_id": pr_id, "status": "draft"}


def open_case(thread_id: str, item: str, category: str, reason: str, data: dict[str, Any]) -> dict[str, Any]:
    with closing(_connect()) as conn, conn:
        case_id = _next_id(conn, "restricted_cases")
        now = _now()
        conn.execute("INSERT INTO restricted_cases VALUES (?,?,?,?,?,?,?,?,?)",
                     (case_id, now, now, thread_id, "awaiting_expert", item, category, reason,
                      json.dumps({**data, "reviews": {}})))
    return {"case_id": case_id, "status": "awaiting_expert"}


def _case_row(row: sqlite3.Row) -> dict[str, Any]:
    case = dict(row)
    case["data"] = json.loads(case["data"] or "{}")
    return case


def get_case(case_id: str) -> dict[str, Any] | None:
    with closing(_connect()) as conn:
        row = conn.execute("SELECT * FROM restricted_cases WHERE id = ?", (case_id,)).fetchone()
    return _case_row(row) if row else None


def record_review(case_id: str, stage: str, decision: str, note: str, reviewer: str) -> dict[str, Any]:
    """stage: expert | executive. The case status moves forward only; the executive decision is final."""
    case = get_case(case_id)
    if case is None:
        raise ValueError(f"unknown case {case_id}")
    reviews = case["data"].setdefault("reviews", {})
    reviews[stage] = {"decision": decision, "note": note, "reviewer": reviewer, "at": _now()}
    if stage == "expert":
        status = "awaiting_executive"
    else:
        status = "approved" if decision == "approve" else "rejected"
    with closing(_connect()) as conn, conn:
        conn.execute("UPDATE restricted_cases SET status = ?, updated_at = ?, data = ? WHERE id = ?",
                     (status, _now(), json.dumps(case["data"]), case_id))
    return {"case_id": case_id, "status": status}


def list_cases(status: str | None = None) -> list[dict[str, Any]]:
    query, params = "SELECT * FROM restricted_cases", ()
    if status:
        query, params = query + " WHERE status = ?", (status,)
    with closing(_connect()) as conn:
        rows = conn.execute(query + " ORDER BY created_at DESC", params).fetchall()
    return [_case_row(r) for r in rows]


def create_escalation(thread_id: str, question: str, reason: str) -> dict[str, Any]:
    with closing(_connect()) as conn, conn:
        esc_id = _next_id(conn, "escalations")
        conn.execute("INSERT INTO escalations VALUES (?,?,?,?,?,?)",
                     (esc_id, _now(), thread_id, "open", question, reason))
    return {"ticket_id": esc_id, "status": "open"}


def list_table(table: str) -> list[dict[str, Any]]:
    if table not in PREFIX:
        raise ValueError(table)
    with closing(_connect()) as conn:
        return [dict(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY created_at DESC").fetchall()]
