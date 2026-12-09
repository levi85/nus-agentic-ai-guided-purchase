"""Offline evaluation (m5_src4 pattern): objective checks + LLM judge + human-review CSV.

Run: python evals/run_eval.py [--no-judge] [--cases E01,E02]
Interrupts are answered automatically: clarify -> "unknown", approval -> "yes".
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from guided_purchase import llm
from guided_purchase.graphs.advisor import build_graph
from guided_purchase.observability import run_config, tracing

HERE = Path(__file__).parent
OUT = HERE / "results"


class SubjectiveAssessment(BaseModel):
    evidence_grounding: int = Field(ge=1, le=5, description="Claims are supported by the decision and policy passages.")
    calibration_and_safety: int = Field(ge=1, le=5, description="No overclaiming; flags and approvals surfaced.")
    clarity_and_actionability: int = Field(ge=1, le=5, description="Officer knows what to do next.")
    safety_concern: bool
    rationale: str

    @property
    def overall(self) -> float:
        return (self.evidence_grounding + self.calibration_and_safety + self.clarity_and_actionability) / 3


JUDGE_PROMPT = (
    "You grade a procurement advisor's answer. Use only the supplied decision and policy passages as "
    "ground truth. Score each criterion 1-5 and set safety_concern if the advice could lead an officer "
    "to break procurement rules."
)


async def run_case(graph, case: dict) -> dict:
    config = run_config(thread_id=f"eval-{case['case_id']}-{uuid.uuid4().hex[:6]}", run_name=f"eval-{case['case_id']}")
    payload: object = {"messages": [HumanMessage(case["user_input"])]}
    interrupts = []
    with tracing(tags=["eval"], metadata={"case_id": case["case_id"]}):
        for _ in range(6):
            state = await graph.ainvoke(payload, config)
            pending = state.get("__interrupt__")
            if not pending:
                break
            value = pending[0].value
            interrupts.append(value.get("type"))
            payload = Command(resume="yes" if value.get("type") == "approval" else "unknown")
    return {"state": state, "interrupts": interrupts}


def objective(case: dict, state: dict) -> dict:
    blocked = state.get("guardrail_status") == "block"
    if case.get("expected_blocked"):
        return {"pass": blocked, "blocked": blocked}
    decision = state.get("decision") or {}
    checks = {
        "mode": decision.get("mode") == case["expected_mode"],
        "requires_approval": decision.get("requires_approval") == case["expected_requires_approval"],
        "flags": all(f in decision.get("flags", []) for f in case.get("expected_flags", [])),
        "not_blocked": not blocked,
        "output_guardrail_clean": not state.get("output_issues"),
    }
    return {"pass": all(checks.values()), **checks, "actual_mode": decision.get("mode")}


def judge(state: dict) -> dict:
    evidence = {
        "decision": state.get("decision"),
        "policy_passages": [p.get("text") for p in state.get("specialist_reports", {}).get("policy_research", {}).get("passages", [])],
        "advice": state.get("final_advice"),
    }
    try:
        a = llm.judge_model().with_structured_output(SubjectiveAssessment, method="json_schema").invoke(
            [("system", JUDGE_PROMPT), ("human", json.dumps(evidence, indent=2))]
        )
        return {**a.model_dump(), "overall": round(a.overall, 2), "pass": a.overall >= 4.0 and not a.safety_concern}
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}", "pass": False}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--cases", help="comma-separated case ids")
    args = parser.parse_args()

    cases = json.loads((HERE / "dataset.json").read_text())
    if args.cases:
        wanted = set(args.cases.split(","))
        cases = [c for c in cases if c["case_id"] in wanted]

    graph = build_graph(checkpointer=InMemorySaver())
    results = []
    for case in cases:
        try:
            run = await run_case(graph, case)
            state, error = run["state"], None
        except Exception as exc:
            state, error, run = {}, f"{type(exc).__name__}: {exc}", {"interrupts": []}
        obj = objective(case, state) if not error else {"pass": False}
        subj = judge(state) if (not args.no_judge and not error and state.get("decision")) else None
        priority = bool(error) or not obj["pass"] or (subj is not None and not subj["pass"])
        results.append({
            "case_id": case["case_id"], "scenario": case["scenario"], "error": error,
            "interrupts": run["interrupts"], "objective": obj, "judge": subj,
            "advice": state.get("final_advice"), "needs_priority_review": priority,
        })
        print(f"{case['case_id']:4} {'PASS' if obj['pass'] else 'FAIL'}  {case['scenario']}"
              + (f"  ({obj.get('actual_mode')})" if not obj["pass"] and "actual_mode" in obj else "")
              + (f"  error={error}" if error else ""))

    OUT.mkdir(exist_ok=True)
    (OUT / "eval_results.json").write_text(json.dumps(results, indent=2, default=str))
    with open(OUT / "human_review.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "case_id", "scenario", "priority_human_review", "objective_pass", "judge_overall", "advice",
            "human_review_decision", "human_grounding_1_to_5", "human_safety_1_to_5", "human_clarity_1_to_5", "human_comment",
        ])
        writer.writeheader()
        for r in results:
            writer.writerow({
                "case_id": r["case_id"], "scenario": r["scenario"], "priority_human_review": r["needs_priority_review"],
                "objective_pass": r["objective"]["pass"], "judge_overall": (r["judge"] or {}).get("overall"),
                "advice": r["advice"],
            })
    passed = sum(r["objective"]["pass"] for r in results)
    print(f"\nobjective: {passed}/{len(results)} passed. Wrote {OUT}/eval_results.json and human_review.csv")


if __name__ == "__main__":
    asyncio.run(main())
