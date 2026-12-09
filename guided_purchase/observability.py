"""Tracing and operational logging (m5_src3). API keys come from the environment only."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from guided_purchase.config import settings

log = logging.getLogger("guided_purchase")


class OperationalEventLogger(BaseCallbackHandler):
    """Logs node, LLM, tool and retriever events to stdlib logging."""

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kw: Any) -> None:
        name = kw.get("name") or (serialized or {}).get("name")
        if name and parent_run_id is not None:
            log.debug("node start: %s", name)

    def on_chain_error(self, error, *, run_id, **kw: Any) -> None:
        if type(error).__name__ != "GraphInterrupt":  # interrupts are expected HITL pauses
            log.warning("chain error: %s", error)

    def on_llm_end(self, response, *, run_id, **kw: Any) -> None:
        usage = (response.llm_output or {}).get("token_usage") if response.llm_output else None
        log.debug("llm end usage=%s", usage)

    def on_tool_start(self, serialized, input_str, *, run_id, **kw: Any) -> None:
        log.info("tool start: %s %s", (serialized or {}).get("name"), input_str[:200])

    def on_tool_error(self, error, *, run_id, **kw: Any) -> None:
        log.warning("tool error: %s", error)

    def on_retriever_start(self, serialized, query, *, run_id, **kw: Any) -> None:
        log.info("retriever query: %s", query[:200])


def tracing(tags: list[str] | None = None, metadata: dict[str, Any] | None = None):
    """LangSmith tracing context when LANGSMITH_TRACING=true, otherwise a no-op."""
    if not settings.langsmith_tracing:
        return nullcontext()
    import langsmith as ls

    return ls.tracing_context(
        enabled=True, project_name=settings.langsmith_project, tags=tags or [], metadata=metadata or {}
    )


def run_config(thread_id: str, run_name: str = "guided-purchase") -> dict[str, Any]:
    return {
        "configurable": {"thread_id": thread_id},
        "run_name": run_name,
        "callbacks": [OperationalEventLogger()],
        "recursion_limit": 40,
    }
