"""Shared driver for the CLI and web app: stream a turn, describe each step, surface interrupts."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from guided_purchase.config import settings
from guided_purchase.graph import build_graph
from guided_purchase.observability import tracing

STEP_LABELS = {
    "input_guardrail": "Input guardrail",
    "refuse": "Refuse / redirect",
    "router": "Router",
    "retrieve_policy": "Retrieve policy clauses (RAG)",
    "draft_answer": "Draft answer + cite clause",
    "grounding_check": "Grounded?",
    "escalate": "Escalate to staff",
    "observe": "Observation",
    "think": "Thought -> Action",
    "parse_quote": "Parse quote PDF (FastMCP)",
    "ask_employee": "Ask employee",
    "match_option": "Match purchase option",
    "catalog_search": "L1 internal catalogue (RAG)",
    "web_search": "L2 Tavily web search",
    "recommend": "Recommend approach + next steps",
    "flag_restricted": "Flag restricted item",
    "expert_review": "Human expert review",
    "executive_decision": "Purchase Executive decision",
    "approval_outcome": "Approval outcome",
    "output_guardrail": "Output guardrail",
}
BRANCH = {
    "retrieve_policy": "policy", "draft_answer": "policy", "grounding_check": "policy", "escalate": "policy",
    "observe": "purchase", "think": "purchase", "parse_quote": "purchase", "ask_employee": "purchase",
    "match_option": "purchase", "catalog_search": "purchase", "web_search": "purchase", "recommend": "purchase",
    "flag_restricted": "restricted", "expert_review": "restricted", "executive_decision": "restricted",
    "approval_outcome": "restricted",
}


def describe(node: str, u: dict[str, Any]) -> str:
    """One-line, human-readable summary of a node's state update."""
    try:
        if node == "input_guardrail":
            g = u["guardrail"]
            pii = f"; PII redacted: {', '.join(g['pii'])}" if g.get("pii") else ""
            return f"{g['status']}" + (f" ({g['kind']}: {g['reason']})" if g["status"] != "pass" else "") + pii
        if node == "router":
            return f"{u['intent']} - {u['route_reason']}"
        if node == "retrieve_policy":
            return ", ".join(f"{c['clause_id']} ({c['relevance']:.2f})" for c in u["policy"]["clauses"])
        if node == "grounding_check":
            p = u["policy"]
            return "yes" if p["grounded"] else "no - " + "; ".join(p["grounding_problems"])
        if node == "escalate":
            return f"ticket {u['escalation'].get('ticket_id')}"
        if node == "observe":
            last = u["react_steps"][-1]
            found = ", ".join(f"{k}={v}" for k, v in last["found"].items()) or "nothing new"
            extra = " | RESTRICTED item detected" if u.get("restricted") else ""
            return f"from {last['source']}: {found}; missing: {', '.join(last['missing']) or 'none'}{extra}"
        if node == "think":
            a = u["next_action"]
            arg = Path(a["args"]["path"]).name if "path" in a["args"] else a["args"].get("question", "")
            return f"{u['react_steps'][-2]['text']} -> {a['tool']}({arg}) [{a['chosen_by']}]"
        if node == "parse_quote":
            o = u["observation"]
            if o.get("error"):
                return f"{o.get('file')}: error {o['error']}"
            d = o.get("detected", {})
            return f"{o.get('file')}: total S${d.get('total_amount')} ({d.get('total_basis')}), supplier {d.get('supplier')}"
        if node == "ask_employee":
            return f"answer: {u['observation'].get('text') or u['observation'].get('error')}"
        if node == "match_option":
            o = u["option"]
            return f"{o['option']} - {o['rule']}" + (f"; flags: {', '.join(o['flags'])}" if o["flags"] else "")
        if node == "catalog_search":
            c = u["catalog"]
            if c["found"]:
                b = c["best"]
                return f"found {b['name']} ({b['supplier']}, S${b['unit_price_sgd']:,.2f}, relevance {b['relevance']:.2f})"
            return "not found" + (" (period-contract items only)" if c["period_contract_only"] else "")
        if node == "web_search":
            w = u["web"]
            return w.get("note") or w.get("error") or f"{len(w['results'])} results"
        if node == "recommend":
            r = u.get("recommendation") or {}
            return f"{u['outcome']}" + (f", draft {r['pr_id']}" if r.get("pr_id") else "")
        if node == "flag_restricted":
            r = u["restricted"]
            return f"case {r['case_id']} - {r['category']}"
        if node in ("expert_review", "executive_decision"):
            key = "expert" if node == "expert_review" else "executive"
            rv = u["reviews"][key]
            return f"{rv['decision']}" + (f" - {rv['note']}" if rv.get("note") else "")
        if node == "approval_outcome":
            return u["restricted"]["status"]
        if node == "output_guardrail":
            issues = u.get("output_issues") or []
            return "pass" if not issues else f"replaced draft with safe template ({'; '.join(issues)[:160]})"
        if node == "refuse":
            return u.get("outcome", "")
    except (KeyError, IndexError, TypeError):
        pass
    return ""


@asynccontextmanager
async def open_graph():
    """Graph with a persistent SQLite checkpointer, so paused (interrupted) threads survive restarts."""
    settings.state_dir.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)) as saver:
        yield build_graph(checkpointer=saver)


def turn_payload(text: str, attachments: list[str] | None = None) -> dict[str, Any]:
    return {"messages": [HumanMessage(text)], "attachments": attachments or []}


def resume_payload(value: Any) -> Command:
    return Command(resume=value)


async def run(graph, payload: Any, config: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
    """Yield {"type": "step", ...} per node, then {"type": "done", ...} with the reply or pending interrupt."""
    with tracing(tags=config.get("tags"), metadata=config.get("metadata")):
        async for chunk in graph.astream(payload, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__" or not isinstance(update, dict):
                    continue
                yield {"type": "step", "node": node, "label": STEP_LABELS.get(node, node),
                       "branch": BRANCH.get(node, "core"), "detail": describe(node, update)}
    yield {"type": "done", **(await thread_view(graph, config))}


async def thread_view(graph, config: dict[str, Any]) -> dict[str, Any]:
    snapshot = await graph.aget_state(config)
    values = snapshot.values or {}
    interrupts = [i.value for i in getattr(snapshot, "interrupts", ())]
    messages = [
        {"role": "employee" if isinstance(m, HumanMessage) else "agent", "text": str(m.content)}
        for m in values.get("messages", []) if isinstance(m, (HumanMessage, AIMessage))
    ]
    return {
        "thread_id": config["configurable"]["thread_id"],
        "interrupt": interrupts[0] if interrupts else None,
        "final": values.get("final") if not interrupts else None,
        "messages": messages,
        "summary": {
            "intent": values.get("intent"),
            "outcome": values.get("outcome"),
            "fields": values.get("fields"),
            "field_sources": values.get("field_sources"),
            "option": {k: (values.get("option") or {}).get(k) for k in ("option", "rule", "flags", "earliest_date")},
            "catalog": {k: (values.get("catalog") or {}).get(k) for k in ("found", "best", "candidates")},
            "web": values.get("web"),
            "restricted": values.get("restricted"),
            "reviews": values.get("reviews"),
            "recommendation": {k: (values.get("recommendation") or {}).get(k) for k in ("pr_id", "next_steps")},
            "escalation": values.get("escalation"),
            "policy": {"clauses": [c.get("clause_id") for c in (values.get("policy") or {}).get("clauses", [])],
                       "grounded": (values.get("policy") or {}).get("grounded")},
            "react_steps": values.get("react_steps"),
            "output_issues": values.get("output_issues"),
        },
    }
