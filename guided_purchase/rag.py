"""ChromaDB vector stores: procurement-policy clauses and the internal catalogue.

Both collections are built from committed files in data/ and rebuilt automatically when those files
(or the embedding model) change, so every developer gets the same index from `git pull`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from functools import lru_cache
from threading import Lock
from typing import Any

import chromadb

from guided_purchase import llm
from guided_purchase.config import settings

log = logging.getLogger(__name__)

POLICY = "policy_clauses"
CATALOG = "internal_catalog"
_CLAUSE_HEADING = re.compile(r"^##\s+(?P<id>[A-Z]+-\d+)\s+(?P<title>.+?)\s*$", re.MULTILINE)
_lock = Lock()
_ready: set[str] = set()


# ---------------------------------------------------------------- source documents
def _read(path) -> str:
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=4)
def _parse_manual(text: str) -> dict[str, dict[str, str]]:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    matches = list(_CLAUSE_HEADING.finditer(text))
    clauses = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = " ".join(text[m.end():end].split())
        clauses[m["id"]] = {"clause_id": m["id"], "title": m["title"], "text": body}
    return clauses


def load_clauses() -> dict[str, dict[str, str]]:
    return _parse_manual(_read(settings.policy_manual))


def load_catalog() -> list[dict[str, Any]]:
    return json.loads(_read(settings.catalog_file))["items"]


def get_clauses(clause_ids: list[str]) -> list[dict[str, str]]:
    """Exact lookup, so cited evidence never depends on retrieval luck."""
    clauses = load_clauses()
    return [clauses[c] for c in dict.fromkeys(clause_ids) if c in clauses]


# ---------------------------------------------------------------- embeddings
def _prefixed(texts: list[str], kind: str) -> list[str]:
    # nomic-embed-text is trained with task prefixes; other models ignore them harmlessly.
    if "nomic" in settings.embed_model:
        return [f"{kind}: {t}" for t in texts]
    return texts


def _embed_documents(texts: list[str]) -> list[list[float]]:
    return llm.embeddings().embed_documents(_prefixed(texts, "search_document"))


def _embed_query(text: str) -> list[float]:
    return llm.embeddings().embed_query(_prefixed([text], "search_query")[0])


# ---------------------------------------------------------------- index build
@lru_cache(maxsize=1)
def _client() -> chromadb.api.ClientAPI:
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(settings.chroma_dir))


def _policy_docs() -> tuple[list[str], list[str], list[dict[str, Any]]]:
    clauses = load_clauses().values()
    return (
        [c["clause_id"] for c in clauses],
        [f"{c['title']}. {c['text']}" for c in clauses],
        [{"clause_id": c["clause_id"], "title": c["title"]} for c in clauses],
    )


def _catalog_docs() -> tuple[list[str], list[str], list[dict[str, Any]]]:
    items = load_catalog()
    return (
        [i["item_id"] for i in items],
        [f"{i['name']}. {i['description']}. Category: {i['category']}. Also known as: {', '.join(i.get('tags', []))}."
         for i in items],
        [{"item_id": i["item_id"], "has_period_contract": bool(i.get("period_contract"))} for i in items],
    )


_SOURCES = {POLICY: (_policy_docs, lambda: settings.policy_manual), CATALOG: (_catalog_docs, lambda: settings.catalog_file)}


def _fingerprint(name: str) -> str:
    _, path = _SOURCES[name]
    return hashlib.sha256(f"{settings.embed_model}\n{_read(path())}".encode()).hexdigest()[:16]


def _collection(name: str, rebuild: bool = False):
    """Open a collection, (re)building it when the source file or embedding model changed."""
    client = _client()
    with _lock:
        fingerprint = _fingerprint(name)
        try:
            collection = client.get_collection(name)
            stale = rebuild or (collection.metadata or {}).get("fingerprint") != fingerprint
        except Exception:  # not created yet
            collection, stale = None, True
        if stale:
            if collection is not None:
                client.delete_collection(name)
            ids, texts, metas = _SOURCES[name][0]()
            log.info("building Chroma collection %s (%d docs)", name, len(ids))
            collection = client.create_collection(name, metadata={"hnsw:space": "cosine", "fingerprint": fingerprint})
            collection.add(ids=ids, documents=texts, metadatas=metas, embeddings=_embed_documents(texts))
        _ready.add(name)
        return collection


def ensure_indexes(rebuild: bool = False) -> dict[str, int]:
    return {name: _collection(name, rebuild).count() for name in (POLICY, CATALOG)}


def _query(name: str, text: str, k: int, where: dict | None = None) -> list[tuple[str, float]]:
    collection = _collection(name)
    result = collection.query(query_embeddings=[_embed_query(text)], n_results=k, where=where)
    ids, distances = result["ids"][0], result["distances"][0]
    return [(i, round(1.0 - d, 4)) for i, d in zip(ids, distances)]  # cosine distance -> similarity


# ---------------------------------------------------------------- search API
def search_policy(query: str, k: int = 4) -> list[dict[str, Any]]:
    clauses = load_clauses()
    return [{**clauses[cid], "relevance": score} for cid, score in _query(POLICY, query, k) if cid in clauses]


_STOP = {"the", "and", "for", "with", "new", "our", "need", "buy", "units", "unit", "pcs", "set", "sets", "office",
         "staff", "item", "items", "purchase", "some", "x"}


def keywords(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {w[:-1] if len(w) > 4 and w.endswith("s") else w for w in words if len(w) >= 3 and w not in _STOP}


def search_catalog(query: str, k: int = 5, period_contract_only: bool = False) -> list[dict[str, Any]]:
    items = {i["item_id"]: i for i in load_catalog()}
    where = {"has_period_contract": True} if period_contract_only else None
    hits = []
    for item_id, score in _query(CATALOG, query, k, where):
        item = items.get(item_id)
        if item:
            text = f"{item['name']} {item['description']} {' '.join(item.get('tags', []))}"
            hits.append({**item, "relevance": score, "keyword_overlap": sorted(keywords(query) & keywords(text))})
    return hits
