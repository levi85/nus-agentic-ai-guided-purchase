"""Terminal chat. Handles human-in-the-loop interrupts by prompting and resuming."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from guided_purchase.graphs.advisor import build_graph
from guided_purchase.observability import run_config, tracing


def _prompt_for(interrupt_value: dict) -> str:
    if interrupt_value.get("type") == "approval":
        d = interrupt_value["decision"]
        print(f"\n[approval needed] mode={d['mode']} value={d['est_total_sgd']} flags={d['flags']}")
        return input(f"{interrupt_value['question']}\n> ")
    print("\n[advisor needs more detail]")
    for q in interrupt_value.get("questions", []):
        print(f"  - {q}")
    return input("> ")


async def chat(verbose: bool) -> None:
    graph = build_graph(checkpointer=InMemorySaver())
    config = run_config(thread_id=str(uuid.uuid4()))
    print("Guided Purchase Advisor. Describe what you need to buy (Ctrl-D to quit).")
    while True:
        try:
            text = input("\nyou> ").strip()
        except EOFError:
            return
        if not text:
            continue
        payload: object = {"messages": [HumanMessage(text)]}
        with tracing(tags=["cli"]):
            while True:
                result = await graph.ainvoke(payload, config)
                if not result.get("__interrupt__"):
                    break
                payload = Command(resume=_prompt_for(result["__interrupt__"][0].value))
        print(f"\nadvisor> {result.get('final_advice', '(no advice)')}")
        if verbose and result.get("decision"):
            print(json.dumps(result["decision"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="print the decision JSON and tool logs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    asyncio.run(chat(args.verbose))


if __name__ == "__main__":
    main()
