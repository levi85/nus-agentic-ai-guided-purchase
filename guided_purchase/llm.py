"""Model factories. Nodes call these at run time so tests can monkeypatch them."""

from __future__ import annotations

from langchain_ollama import ChatOllama, OllamaEmbeddings

from guided_purchase.config import settings


def chat_model(temperature: float = 0.0) -> ChatOllama:
    return ChatOllama(
        model=settings.chat_model, base_url=settings.ollama_base_url, temperature=temperature
    )


def judge_model() -> ChatOllama:
    """A different model family from the agent, so the judge doesn't grade its own style."""
    return ChatOllama(model=settings.judge_model, base_url=settings.ollama_base_url, temperature=0)


def embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_base_url)
