"""Command line entry point:  guided-purchase <command>

  doctor   check Python, Ollama, models, data files and optional integrations
  ingest   build (or --rebuild) the ChromaDB policy + catalogue indexes
  chat     terminal chat (the default command)
  web      local web app: employee chat + reviewer console    (http://127.0.0.1:8080)
  mcp      run the FastMCP tool server over HTTP               (http://127.0.0.1:8765/mcp)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import sys
import uuid
from pathlib import Path

from guided_purchase.config import settings

OK, WARN, FAIL = "[ OK ]", "[WARN]", "[FAIL]"


# ------------------------------------------------------------------ doctor
def doctor(deep: bool) -> int:
    import httpx

    failures = 0

    def report(status: str, text: str) -> None:
        nonlocal failures
        failures += status == FAIL
        print(f"{status} {text}")

    v = sys.version_info
    report(OK if (3, 12) <= v[:2] < (3, 14) else FAIL, f"Python {v.major}.{v.minor}.{v.micro} (need 3.12 or 3.13)")

    try:
        tags = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=5).json()
        names = {m["name"] for m in tags.get("models", [])}
        report(OK, f"Ollama reachable at {settings.ollama_base_url}")
        for role, name in (("chat", settings.chat_model), ("judge", settings.judge_model), ("embed", settings.embed_model)):
            present = name in names or f"{name}:latest" in names
            report(OK if present else FAIL, f"{role} model {name}" + ("" if present else f"  ->  run: ollama pull {name}"))
    except Exception as error:
        report(FAIL, f"Ollama not reachable at {settings.ollama_base_url} ({type(error).__name__}). "
                     "Install from https://ollama.com and make sure it is running.")

    try:
        from guided_purchase import rag
        from guided_purchase.policy.restricted import _patterns

        report(OK, f"policy manual: {len(rag.load_clauses())} clauses ({settings.policy_manual.name})")
        report(OK, f"catalogue: {len(rag.load_catalog())} items; restricted terms: {len(_patterns())}")
        samples = sorted(settings.samples_dir.glob("*.pdf"))
        report(OK if samples else WARN, f"sample quotes: {len(samples)} in {settings.samples_dir}")
    except Exception as error:
        report(FAIL, f"data files: {type(error).__name__}: {error}")

    try:
        settings.state_dir.mkdir(parents=True, exist_ok=True)
        probe = settings.state_dir / ".write-test"
        probe.write_text("ok")
        probe.unlink()
        report(OK, f"state folder writable: {settings.state_dir}")
    except Exception as error:
        report(FAIL, f"state folder {settings.state_dir} not writable: {error}")

    report(OK if settings.tavily_api_key else WARN,
           "Tavily web search " + ("configured" if settings.tavily_api_key else "not configured (L2 fallback disabled; optional)"))
    report(OK if settings.langsmith_tracing else WARN,
           "LangSmith tracing " + ("on" if settings.langsmith_tracing else "off (optional)"))
    report(OK, "MCP server: " + (settings.mcp_url or "in-process (default)"))

    if deep and not failures:
        try:
            from guided_purchase import rag

            counts = rag.ensure_indexes()
            report(OK, f"Chroma indexes ready: {counts}")
            hit = rag.search_policy("How many quotations do I need for a small purchase?", 1)[0]
            report(OK, f"policy retrieval works (top clause {hit['clause_id']}, relevance {hit['relevance']:.2f})")
        except Exception as error:
            report(FAIL, f"embedding / Chroma: {type(error).__name__}: {error}")
        try:
            from guided_purchase import llm

            reply = asyncio.run(llm.generate("Reply with the single word: ready", "ping"))
            report(OK if reply else FAIL, f"chat model replied: {reply!r}")
        except Exception as error:
            report(FAIL, f"chat model: {type(error).__name__}: {error}")

    print("\nAll required checks passed." if not failures else f"\n{failures} required check(s) failed.")
    return 1 if failures else 0


# ------------------------------------------------------------------ chat
def _stage_attachment(path_text: str) -> str | None:
    """Copy a PDF into the uploads folder (the MCP server only reads uploads and bundled samples)."""
    source = Path(path_text.strip().strip('"').strip("'")).expanduser()
    if not source.is_file():
        candidate = settings.samples_dir / path_text.strip()
        source = candidate if candidate.is_file() else source
    if not source.is_file() or source.suffix.lower() != ".pdf":
        print(f"  ! not a PDF file: {source}")
        return None
    if source.resolve().is_relative_to(settings.samples_dir.resolve()):
        return str(source.resolve())
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    target = settings.uploads_dir / f"{uuid.uuid4().hex[:8]}_{source.name}"
    shutil.copyfile(source, target)
    return str(target)


def _review_prompt(value: dict) -> dict:
    print(f"\n  == {value['role']} review: case {value.get('case_id')} ==")
    print(f"  item: {value.get('item')}\n  category: {value.get('category')}\n  reason: {value.get('reason')}")
    if value.get("expert"):
        print(f"  safety expert said: {value['expert']['decision']} {value['expert'].get('note', '')}")
    print("  (in the web app this appears in the Reviewer console)")
    decision = input(f"  {value['role']} - approve or reject? > ").strip().lower() or "reject"
    note = input("  note > ").strip()
    return {"decision": decision, "note": note, "reviewer": f"cli-{value['role'].lower().replace(' ', '-')}"}


async def chat(quiet: bool) -> None:
    from guided_purchase.observability import run_config
    from guided_purchase.runner import open_graph, resume_payload, run, turn_payload

    print("Purchase Guide Agent - type your question or purchase request.")
    print("Commands: /attach <pdf path or sample name>   /samples   /new   /quit\n")
    async with open_graph() as graph:
        config = run_config(str(uuid.uuid4()), surface="cli")
        pending: list[str] = []
        payload = None
        while True:
            if payload is None:
                try:
                    text = input("you> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    return
                if not text:
                    continue
                if text in ("/quit", "/exit"):
                    return
                if text == "/new":
                    config, pending = run_config(str(uuid.uuid4()), surface="cli"), []
                    print("  (new conversation)")
                    continue
                if text == "/samples":
                    for p in sorted(settings.samples_dir.glob("*.pdf")):
                        print(f"  {p.name}")
                    continue
                if text.startswith("/attach "):
                    staged = _stage_attachment(text[8:])
                    if staged:
                        pending.append(staged)
                        print(f"  attached {Path(staged).name} (sent with your next message)")
                    continue
                payload, pending = turn_payload(text, pending), []

            done = None
            async for event in run(graph, payload, config):
                if event["type"] == "step" and not quiet:
                    print(f"  . {event['label']}: {event['detail']}")
                elif event["type"] == "done":
                    done = event
            payload = None

            interrupt = done and done["interrupt"]
            if interrupt and interrupt["type"] == "ask_employee":
                print(f"\nagent> {interrupt['question']}")
                answer = input("you> ").strip()
                files = []
                if answer.startswith("/attach "):
                    staged = _stage_attachment(answer[8:])
                    files, answer = ([staged] if staged else []), "attached quotation"
                payload = resume_payload({"text": answer, "attachments": files})
            elif interrupt:
                last_agent = next((m["text"] for m in reversed(done["messages"]) if m["role"] == "agent"), "")
                print(f"\nagent> {last_agent}")
                payload = resume_payload(_review_prompt(interrupt))
            elif done:
                print(f"\nagent> {done['final']}\n")


# ------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser(prog="guided-purchase", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command")
    d = sub.add_parser("doctor", help="check the local setup")
    d.add_argument("--deep", action="store_true", help="also build indexes and call the models")
    i = sub.add_parser("ingest", help="build the ChromaDB indexes")
    i.add_argument("--rebuild", action="store_true")
    c = sub.add_parser("chat", help="terminal chat")
    c.add_argument("-q", "--quiet", action="store_true", help="hide the step trace")
    w = sub.add_parser("web", help="local web app")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8080)
    m = sub.add_parser("mcp", help="FastMCP tool server over HTTP")
    m.add_argument("--host", default="127.0.0.1")
    m.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    command = args.command or "chat"
    if command == "doctor":
        raise SystemExit(doctor(args.deep))
    if command == "ingest":
        from guided_purchase import rag

        print(json.dumps(rag.ensure_indexes(rebuild=args.rebuild), indent=2))
    elif command == "web":
        import uvicorn

        print(f"Purchase Guide Agent web app: http://{args.host}:{args.port}")
        uvicorn.run("guided_purchase.web.app:app", host=args.host, port=args.port, log_level="warning")
    elif command == "mcp":
        from guided_purchase.mcp_server import run_http

        print(f"FastMCP server: http://{args.host}:{args.port}/mcp  (set MCP_SERVER_URL to this to use it)")
        run_http(args.host, args.port)
    else:
        asyncio.run(chat(getattr(args, "quiet", False)))


if __name__ == "__main__":
    main()
