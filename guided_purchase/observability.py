"""Tracing (LangSmith, optional) and run config. API keys come from the environment only.

LangSmith tracing is switched on purely by environment variables (LANGSMITH_TRACING=true + LANGSMITH_API_KEY);
LangChain/LangGraph pick them up automatically. `tracing()` adds project name, tags and metadata.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import Any

from guided_purchase.config import settings

log = logging.getLogger("guided_purchase")


def tracing(tags: list[str] | None = None, metadata: dict[str, Any] | None = None):
    if not settings.langsmith_tracing:
        return nullcontext()
    import langsmith as ls

    return ls.tracing_context(enabled=True, project_name=settings.langsmith_project,
                              tags=tags or [], metadata=metadata or {})


def run_config(thread_id: str, *, surface: str = "cli") -> dict[str, Any]:
    return {
        "configurable": {"thread_id": thread_id},
        "run_name": "purchase-guide",
        "tags": [surface],
        "metadata": {"thread_id": thread_id, "surface": surface},
        "recursion_limit": 60,
    }
