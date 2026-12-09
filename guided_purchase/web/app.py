"""Local web app: employee chat (with quote-PDF upload), live agent trace, reviewer console, records.

Run with `guided-purchase web`. Talks to the graph in-process with a persistent SQLite checkpointer, so a
restricted-item request paused for review survives a server restart and can be resumed from the console.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from guided_purchase import rag, records
from guided_purchase.config import settings
from guided_purchase.observability import run_config
from guided_purchase.runner import open_graph, resume_payload, run, thread_view, turn_payload

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with open_graph() as graph:
        app.state.graph = graph
        app.state.index_status = "building"

        async def warm() -> None:  # build Chroma indexes in the background so the first question is fast
            try:
                counts = await asyncio.to_thread(rag.ensure_indexes)
                app.state.index_status = f"ready {counts}"
            except Exception as error:
                app.state.index_status = f"error: {type(error).__name__}: {error}"
                log.warning("index warm-up failed: %s", error)

        task = asyncio.create_task(warm())
        yield
        task.cancel()


app = FastAPI(title="Purchase Guide Agent", lifespan=lifespan)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"chat_model": settings.chat_model, "judge_model": settings.judge_model,
            "embed_model": settings.embed_model, "indexes": app.state.index_status,
            "web_search": bool(settings.tavily_api_key), "tracing": settings.langsmith_tracing,
            "mcp": settings.mcp_url or "in-process"}


@app.get("/api/samples")
async def samples() -> list[str]:
    return sorted(p.name for p in settings.samples_dir.glob("*.pdf"))


@app.get("/api/samples/{name}")
async def sample_file(name: str) -> FileResponse:
    path = (settings.samples_dir / name).resolve()
    if not path.is_relative_to(settings.samples_dir.resolve()) or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="application/pdf")


async def _save_uploads(files: list[UploadFile]) -> list[str]:
    saved = []
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    for f in files or []:
        if not f.filename:
            continue
        data = await f.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"{f.filename} is larger than {settings.max_upload_mb} MB")
        if not data.startswith(b"%PDF"):
            raise HTTPException(415, f"{f.filename} is not a PDF")
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(f.filename).name)[:80]
        target = settings.uploads_dir / f"{uuid.uuid4().hex[:8]}_{safe}"
        target.write_bytes(data)
        saved.append(str(target))
    return saved


def _samples(names: str) -> list[str]:
    paths = []
    for name in filter(None, (n.strip() for n in names.split(","))):
        path = (settings.samples_dir / name).resolve()
        if path.is_relative_to(settings.samples_dir.resolve()) and path.is_file():
            paths.append(str(path))
    return paths


def _stream(thread_id: str, payload: Any, surface: str) -> StreamingResponse:
    async def events() -> AsyncIterator[bytes]:
        async with _locks[thread_id]:
            try:
                async for event in run(app.state.graph, payload, run_config(thread_id, surface=surface)):
                    yield (json.dumps(event, default=str) + "\n").encode()
            except Exception as error:
                log.exception("run failed")
                yield (json.dumps({"type": "error", "message": f"{type(error).__name__}: {error}"}) + "\n").encode()

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/api/chat")
async def chat(thread_id: str = Form(...), message: str = Form(...), samples: str = Form(""),
               files: list[UploadFile] = File(default=[])) -> StreamingResponse:
    attachments = [*await _save_uploads(files), *_samples(samples)]
    return _stream(thread_id, turn_payload(message, attachments), "web")


@app.post("/api/resume")
async def resume(thread_id: str = Form(...), value: str = Form(...), samples: str = Form(""),
                 files: list[UploadFile] = File(default=[])) -> StreamingResponse:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        parsed = value
    attachments = [*await _save_uploads(files), *_samples(samples)]
    if attachments:
        parsed = {"text": parsed if isinstance(parsed, str) else parsed.get("text", ""), "attachments": attachments}
    return _stream(thread_id, resume_payload(parsed), "web-review" if isinstance(parsed, dict) and "decision" in parsed else "web")


@app.get("/api/threads/{thread_id}")
async def thread(thread_id: str) -> dict[str, Any]:
    return await thread_view(app.state.graph, run_config(thread_id, surface="web"))


@app.get("/api/cases")
async def cases() -> list[dict[str, Any]]:
    return await asyncio.to_thread(records.list_cases)


@app.get("/api/records")
async def all_records() -> dict[str, Any]:
    return {
        "purchase_requests": await asyncio.to_thread(records.list_table, "purchase_requests"),
        "escalations": await asyncio.to_thread(records.list_table, "escalations"),
    }


@app.get("/api/graph")
async def graph_mermaid() -> dict[str, str]:
    return {"mermaid": app.state.graph.get_graph().draw_mermaid()}
