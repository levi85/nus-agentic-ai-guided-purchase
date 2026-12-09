"""All model access goes through the three helpers here (structured / generate / choose_tool).

* role="chat"  -> OLLAMA_CHAT_MODEL  (llama3.1:8b): routing, extraction, ReAct, drafting.
* role="judge" -> OLLAMA_JUDGE_MODEL (qwen3:8b):    grounding checks and eval judging, a different model
                  family so the checker does not grade its own style.

Nodes never build models themselves, so tests replace these helpers with scripted fakes.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Any, Literal, TypeVar

from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pydantic import BaseModel

from guided_purchase.config import settings

log = logging.getLogger(__name__)
Role = Literal["chat", "judge"]
T = TypeVar("T", bound=BaseModel)


@lru_cache(maxsize=4)
def _model(name: str, temperature: float) -> ChatOllama:
    kwargs: dict[str, Any] = {
        "model": name,
        "base_url": settings.ollama_base_url,
        "temperature": temperature,
        "client_kwargs": {"timeout": settings.llm_timeout_s},
    }
    if name.startswith("qwen3"):
        kwargs["reasoning"] = False  # qwen3 "thinking" adds latency and breaks JSON-only replies
    return ChatOllama(**kwargs)


def model(role: Role = "chat", temperature: float = 0.0) -> ChatOllama:
    return _model(settings.judge_model if role == "judge" else settings.chat_model, temperature)


def embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_base_url)


def _messages(system: str, user: str) -> list[tuple[str, str]]:
    return [("system", system), ("human", user)]


async def structured(schema: type[T], system: str, user: str, role: Role = "chat") -> T | None:
    """JSON-schema constrained output. Returns None (never raises) so callers can fall back to rules."""
    try:
        runnable = model(role).with_structured_output(schema, method="json_schema")
        result = await runnable.ainvoke(_messages(system, user))
        return result if isinstance(result, schema) else (schema.model_validate(result) if result else None)
    except Exception as error:  # model down, bad JSON, validation error
        log.warning("structured(%s) failed: %s: %s", schema.__name__, type(error).__name__, error)
        return None


_PREAMBLE = re.compile(r"^\s*(here(?:'s| is| are)|sure|certainly|of course)\b[^\n]*:\s*\n+", re.IGNORECASE)


async def generate(system: str, user: str, role: Role = "chat", temperature: float = 0.2) -> str | None:
    """Free-text generation. Returns None on failure; callers use a deterministic template instead."""
    try:
        reply = await model(role, temperature).ainvoke(_messages(system, user))
        return _PREAMBLE.sub("", str(reply.content)).strip() or None
    except Exception as error:
        log.warning("generate failed: %s: %s", type(error).__name__, error)
        return None


async def choose_tool(system: str, user: str, tools: list[BaseTool]) -> AIMessage | None:
    """One ReAct 'Thought -> Action' step: the model may answer with tool calls. None on failure."""
    try:
        reply = await model("chat").bind_tools(tools).ainvoke(_messages(system, user))
        return reply if isinstance(reply, AIMessage) else None
    except Exception as error:
        log.warning("choose_tool failed: %s: %s", type(error).__name__, error)
        return None
