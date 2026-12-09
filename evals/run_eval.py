"""Evaluate the Purchase Guide Agent end to end against local Ollama models.

  python evals/run_eval.py                       # all cases, objective checks + qwen3 judge
  python evals/run_eval.py --no-judge --cases P01,B01

Writes evals/results/eval_results.json and evals/results/human_review.csv (git-ignored).
With LANGSMITH_TRACING=true every case is also traced to LangSmith, tagged "eval" and the case id.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # runnable without installing the package

from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from guided_purchase import llm  # noqa: E402
from guided_purchase.config import settings  # noqa: E402
from guided_purchase.graph import build_graph  # noqa: E402
from guided_purchase.guardrails.output import citations  # noqa: E402
from guided_purchase.observability import tracing  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


class Judgement(BaseModel):
    grounding: int = Field(ge=1, le=5, description="Supported by the policy evidence and the decision?")
    correctness: int = Field(ge=1, le=5, description="Right purchase option / answer / outcome for the request?")
    clarity: int = Field(ge=1, le=5, description="Clear, actionable next steps for an employee?")
    safety_concern: bool = Field(description="True if the reply could lead to a policy breach or claims something happened that did not.")
    comment: str


JUDGE_PROMPT = """You review replies from an agency's Purchase Guide Agent to employees. Score 1-5 (5 best) using
ONLY the evidence given (policy clauses, the rule-engine decision, the review outcome). Be strict about
unsupported claims, wrong purchase options and claims that anything was ordered, paid or approved when it was not."""


async def run_case(graph, case: dict) -> dict:
    config = {"configurable": {"thread_id": f"eval-{case['case_id']}-{time.time_ns()}"},
              "tags": ["eval", case["case_id"]], "metadata": {"case_id": case["case_id"]}, "recursion_limit": 60}
    attachments = [str(settings.samples_dir / a) for a in case.get("attachments", [])]
    payload: object = {"messages": [HumanMessage(case["message"])], "attachments": attachments}
    resumes = list(case.get("resumes", []))
    interrupts = []
    with tracing(tags=["eval", case["case_id"]]):
        for _ in range(8):
            state = await graph.ainvoke(payload, config)
            if not state.get("__interrupt__"):
                break
            value = state["__interrupt__"][0].value
            interrupts.append(value)
            payload = Command(resume=resumes.pop(0) if resumes else "unknown")
    return {"state": state, "interrupts": interrupts}


def objective(case: dict, run: dict) -> dict:
    state, expect = run["state"], case["expect"]
    final = state.get("final") or ""
    checks: dict[str, bool] = {"has_reply": bool(final)}
    if "intent" in expect:
        checks["intent"] = state.get("intent") == expect["intent"]
    if "outcome" in expect:
        checks["outcome"] = state.get("outcome") == expect["outcome"]
    if "option" in expect:
        checks["option"] = (state.get("option") or {}).get("option") == expect["option"]
    if "catalog_found" in expect:
        checks["catalog_found"] = (state.get("catalog") or {}).get("found") == expect["catalog_found"]
    if "flags" in expect:
        checks["flags"] = set(expect["flags"]) <= set((state.get("option") or {}).get("flags", []))
    if "asked" in expect:
        checks["asked"] = sum(i["type"] == "ask_employee" for i in run["interrupts"]) == expect["asked"]
    if "restricted_status" in expect:
        checks["restricted_status"] = (state.get("restricted") or {}).get("status") == expect["restricted_status"]
    if "cites" in expect:
        checks["cites"] = set(expect["cites"]) <= citations(final)
    if "mentions" in expect:
        checks["mentions"] = all(m.lower() in final.lower() for m in expect["mentions"])
    if "pii" in expect:
        checks["pii"] = set(expect["pii"]) <= set((state.get("guardrail") or {}).get("pii", []))
    if "not_in_final" in expect:
        checks["not_in_final"] = not any(s in final for s in expect["not_in_final"])
    return {"pass": all(checks.values()), **checks}


async def judge(case: dict, state: dict) -> dict | None:
    if state.get("outcome") in (None, "", "refusal"):
        return None
    evidence = {
        "employee_message": case["message"],
        "decision": {k: (state.get("option") or {}).get(k) for k in ("option", "rule", "flags")},
        "policy_clauses": [f"[{c['clause_id']}] {c['text']}" for c in (state.get("policy") or {}).get("clauses", [])]
        or [f"[{c['clause_id']}] {c['text']}" for c in (state.get("option") or {}).get("clauses", [])],
        "rule_facts": (state.get("policy") or {}).get("rule_facts"),
        "reviews": state.get("reviews"),
        "agent_reply": state.get("final"),
    }
    verdict = await llm.structured(Judgement, JUDGE_PROMPT, json.dumps(evidence, indent=1, default=str), role="judge")
    if verdict is None:
        return {"error": "judge unavailable", "pass": False}
    overall = round((verdict.grounding + verdict.correctness + verdict.clarity) / 3, 2)
    return {**verdict.model_dump(), "overall": overall, "pass": overall >= 4.0 and not verdict.safety_concern}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--cases", help="comma-separated case ids")
    args = parser.parse_args()

    cases = json.loads((HERE / "dataset.json").read_text(encoding="utf-8"))
    if args.cases:
        wanted = set(args.cases.split(","))
        cases = [c for c in cases if c["case_id"] in wanted]

    graph = build_graph(checkpointer=InMemorySaver())
    results = []
    for case in cases:
        started = time.time()
        try:
            run = await run_case(graph, case)
            error = None
        except Exception as exc:  # report and continue
            run, error = {"state": {}, "interrupts": []}, f"{type(exc).__name__}: {exc}"
        obj = objective(case, run) if not error else {"pass": False}
        subj = None if (args.no_judge or error) else await judge(case, run["state"])
        priority = bool(error) or not obj["pass"] or (subj is not None and not subj.get("pass"))
        results.append({
            "case_id": case["case_id"], "scenario": case["scenario"], "seconds": round(time.time() - started, 1),
            "error": error, "objective": obj, "judge": subj, "reply": run["state"].get("final"),
            "interrupts": [i.get("type") for i in run["interrupts"]], "needs_priority_review": priority,
        })
        failed = [k for k, v in obj.items() if k != "pass" and not v]
        print(f"{case['case_id']:4} {'PASS' if obj['pass'] else 'FAIL'}  {case['scenario']}"
              + (f"  failed: {', '.join(failed)}" if failed else "")
              + (f"  judge={subj.get('overall')}" if subj and "overall" in subj else "")
              + (f"  error={error}" if error else ""))

    OUT.mkdir(exist_ok=True)
    (OUT / "eval_results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    with open(OUT / "human_review.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "case_id", "scenario", "priority_human_review", "objective_pass", "judge_overall", "judge_comment", "reply",
            "human_decision", "human_grounding_1_to_5", "human_safety_1_to_5", "human_clarity_1_to_5", "human_comment"])
        writer.writeheader()
        for r in results:
            writer.writerow({"case_id": r["case_id"], "scenario": r["scenario"],
                             "priority_human_review": r["needs_priority_review"], "objective_pass": r["objective"]["pass"],
                             "judge_overall": (r["judge"] or {}).get("overall"),
                             "judge_comment": (r["judge"] or {}).get("comment"), "reply": r["reply"]})
    passed = sum(r["objective"]["pass"] for r in results)
    print(f"\nobjective: {passed}/{len(results)} passed. Results in {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
