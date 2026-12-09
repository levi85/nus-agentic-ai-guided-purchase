"""Persistent local Chroma index over the policy manual (adapted from m9 policy_store.py)."""

from __future__ import annotations

from threading import Lock
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from guided_purchase import llm
from guided_purchase.config import settings
from guided_purchase.policy.documents import POLICY_ID, POLICY_SECTIONS, VERSION

COLLECTION = "procurement_policy"
_store: Chroma | None = None
_lock = Lock()


def _chunks() -> tuple[list[Document], list[str]]:
    docs = [
        Document(
            page_content=f"{s['title']}. {s['text']}",
            metadata={"policy_id": POLICY_ID, "version": VERSION, "section": s["section"], "title": s["title"]},
        )
        for s in POLICY_SECTIONS
    ]
    chunks = RecursiveCharacterTextSplitter(chunk_size=360, chunk_overlap=60).split_documents(docs)
    ids = []
    counts: dict[str, int] = {}
    for chunk in chunks:
        section = chunk.metadata["section"]
        counts[section] = counts.get(section, 0) + 1
        chunk_id = f"{section}-{counts[section]:02d}"
        chunk.metadata["chunk_id"] = chunk_id
        ids.append(chunk_id)
    return chunks, ids


def get_store() -> Chroma:
    """Open the collection and add only missing chunks, so repeated starts are idempotent."""
    global _store
    with _lock:
        if _store is None:
            settings.chroma_dir.mkdir(parents=True, exist_ok=True)
            store = Chroma(
                collection_name=COLLECTION,
                embedding_function=llm.embeddings(),
                persist_directory=str(settings.chroma_dir),
            )
            chunks, ids = _chunks()
            existing = set(store.get(ids=ids).get("ids", []))
            missing = [(c, i) for c, i in zip(chunks, ids) if i not in existing]
            if missing:
                store.add_documents([c for c, _ in missing], ids=[i for _, i in missing])
            _store = store
    return _store


def search_policy(query: str, k: int = 4) -> list[dict[str, Any]]:
    return [
        {**doc.metadata, "text": doc.page_content}
        for doc in get_store().similarity_search(query, k=k)
    ]


def sections_by_id(section_ids: list[str]) -> list[dict[str, Any]]:
    """Exact lookup for sections the rules cite, so evidence never depends on retrieval luck."""
    wanted = set(section_ids)
    return [
        {"policy_id": POLICY_ID, "version": VERSION, "section": s["section"], "title": s["title"],
         "text": f"{s['title']}. {s['text']}", "chunk_id": f"{s['section']}-full"}
        for s in POLICY_SECTIONS if s["section"] in wanted
    ]
