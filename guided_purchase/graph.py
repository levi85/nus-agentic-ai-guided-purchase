"""Purchase Guide Agent graph (mirrors docs/purchase_guide_agent_flow.mmd).

START -> input_guardrail --blocked--> refuse -> END
             | pass
           router --policy_question--> retrieve_policy -> draft_answer -> grounding_check --no--> escalate --+
             |                                                               | yes                        |
             |--purchase_request--> observe <-> think -> (parse_quote | ask_employee) -> observe ...     |
             |                        | complete                                                          |
             |                        v                                                                    |
             |                      match_option -> catalog_search --found--> recommend ------------------+
             |                                          | not found                                      |
             |                                          v                                                 |
             |                                       web_search -> recommend                              |
             |                 (restricted item detected in observe) --+                                 |
             |--restricted_item--> flag_restricted <---------------------+                                 |
                                     -> expert_review (interrupt) -> executive_decision (interrupt)        |
                                     -> approval_outcome ------------------------------------------------- +
                                                                                                           v
                                                                                      output_guardrail -> END
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from guided_purchase.nodes import entry, policy_qa, purchase, respond, restricted
from guided_purchase.state import AgentState, TurnInput


def build_graph(checkpointer=None):
    """Aegra supplies its own Postgres checkpointer; the CLI, web app and tests pass one in."""
    g = StateGraph(AgentState, input_schema=TurnInput)

    g.add_node("input_guardrail", entry.input_guardrail)
    g.add_node("refuse", entry.refuse)
    g.add_node("router", entry.router)
    # 1. Policy Q&A
    g.add_node("retrieve_policy", policy_qa.retrieve_policy)
    g.add_node("draft_answer", policy_qa.draft_answer)
    g.add_node("grounding_check", policy_qa.grounding_check)
    g.add_node("escalate", policy_qa.escalate)
    # 2. Purchase Check
    g.add_node("observe", purchase.observe)
    g.add_node("think", purchase.think)
    g.add_node("parse_quote", purchase.parse_quote)
    g.add_node("ask_employee", purchase.ask_employee)
    g.add_node("match_option", purchase.match_option)
    g.add_node("catalog_search", purchase.catalog_search)
    g.add_node("web_search", purchase.web_search)
    g.add_node("recommend", purchase.recommend)
    # 3. Restricted Items
    g.add_node("flag_restricted", restricted.flag_restricted)
    g.add_node("expert_review", restricted.expert_review)
    g.add_node("executive_decision", restricted.executive_decision)
    g.add_node("approval_outcome", restricted.approval_outcome)
    # Output
    g.add_node("output_guardrail", respond.output_guardrail)

    g.add_edge(START, "input_guardrail")
    g.add_conditional_edges("input_guardrail", entry.route_after_guardrail, ["router", "refuse"])
    g.add_edge("refuse", END)
    g.add_conditional_edges("router", entry.route_by_intent, ["retrieve_policy", "observe", "flag_restricted"])

    g.add_edge("retrieve_policy", "draft_answer")
    g.add_edge("draft_answer", "grounding_check")
    g.add_conditional_edges("grounding_check", policy_qa.route_after_grounding, ["output_guardrail", "escalate"])
    g.add_edge("escalate", "output_guardrail")

    g.add_conditional_edges("observe", purchase.route_after_observe,
                            ["flag_restricted", "match_option", "think", "recommend"])
    g.add_conditional_edges("think", purchase.route_action, ["parse_quote", "ask_employee"])
    g.add_edge("parse_quote", "observe")
    g.add_edge("ask_employee", "observe")
    g.add_edge("match_option", "catalog_search")
    g.add_conditional_edges("catalog_search", purchase.route_after_catalog, ["recommend", "web_search"])
    g.add_edge("web_search", "recommend")
    g.add_edge("recommend", "output_guardrail")

    g.add_edge("flag_restricted", "expert_review")
    g.add_edge("expert_review", "executive_decision")
    g.add_edge("executive_decision", "approval_outcome")
    g.add_edge("approval_outcome", "output_guardrail")

    g.add_edge("output_guardrail", END)
    return g.compile(checkpointer=checkpointer, name="purchase_guide")


# Module-level graph for Aegra / LangGraph servers (they inject persistence).
graph = build_graph()
