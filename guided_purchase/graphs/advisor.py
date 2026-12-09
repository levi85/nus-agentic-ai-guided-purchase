"""Main guided-purchase graph.

START -> input_guardrails -> intake -> (ask_user <-> intake)* -> [price_research || policy_research]
      -> decide -> (ask_user if value unknown) -> review -> approval -> summarize -> output_guardrails -> END
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from guided_purchase.config import settings
from guided_purchase.graphs.policy_research import graph as policy_research_graph
from guided_purchase.nodes.decide import approval, decide, review
from guided_purchase.nodes.intake import ask_user, input_guardrails, intake, reject
from guided_purchase.nodes.price_research import price_research
from guided_purchase.nodes.summarize import output_guardrails, summarize
from guided_purchase.state import AdvisorState

RESEARCH = ["price_research", "policy_research"]


def _can_ask(state: AdvisorState) -> bool:
    return bool(state.get("pending_questions")) and state.get("clarify_rounds", 0) < settings.max_clarify_rounds


def route_after_guardrails(state: AdvisorState) -> str:
    return "intake" if state.get("guardrail_status") == "allow" else "reject"


def route_after_intake(state: AdvisorState) -> str | list[str]:
    return "ask_user" if _can_ask(state) else RESEARCH  # a list fans out in parallel


def route_after_ask(state: AdvisorState) -> str:
    return "reject" if state.get("guardrail_status") == "block" else "intake"


def route_after_decide(state: AdvisorState) -> str:
    return "ask_user" if _can_ask(state) else "review"


def build_graph(checkpointer=None):
    """Aegra/LangGraph server supplies persistence; the CLI and tests pass a checkpointer."""
    builder = StateGraph(AdvisorState)
    builder.add_node("input_guardrails", input_guardrails)
    builder.add_node("reject", reject)
    builder.add_node("intake", intake)
    builder.add_node("ask_user", ask_user)
    builder.add_node("price_research", price_research)
    builder.add_node("policy_research", policy_research_graph)
    builder.add_node("decide", decide)
    builder.add_node("review", review)
    builder.add_node("approval", approval)
    builder.add_node("summarize", summarize)
    builder.add_node("output_guardrails", output_guardrails)

    builder.add_edge(START, "input_guardrails")
    builder.add_conditional_edges("input_guardrails", route_after_guardrails, ["intake", "reject"])
    builder.add_conditional_edges("intake", route_after_intake, ["ask_user", *RESEARCH])
    builder.add_conditional_edges("ask_user", route_after_ask, ["intake", "reject"])
    builder.add_edge(RESEARCH, "decide")  # fan-in waits for both specialists
    builder.add_conditional_edges("decide", route_after_decide, ["ask_user", "review"])
    builder.add_edge("review", "approval")
    builder.add_edge("approval", "summarize")
    builder.add_edge("summarize", "output_guardrails")
    builder.add_edge("output_guardrails", END)
    builder.add_edge("reject", END)
    return builder.compile(checkpointer=checkpointer)


graph = build_graph()
