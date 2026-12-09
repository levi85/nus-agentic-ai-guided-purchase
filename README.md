# Purchase Guide Agent

A LangGraph agent that helps employees buy things the right way. It answers **procurement policy questions**,
checks **purchase requests** (including supplier quote PDFs) and recommends the purchase option, and routes
**restricted items** to a human expert and the Purchase Executive. Everything runs locally on Ollama.

The implementation follows [`docs/purchase_guide_agent_flow.mmd`](docs/purchase_guide_agent_flow.mmd) node for node.

> **Illustrative data.** The procurement manual, thresholds, catalogue, suppliers and sample quotes are for a
> fictional agency. Replace them (see [Customising](#customising)) before relying on the advice.

---

## Quick start

**You need:** [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you), [Ollama](https://ollama.com/download)
running, about 10 GB of disk for models, and 16 GB of RAM recommended. Docker is only needed for the optional Aegra deployment.

**macOS / Linux**
```bash
git clone <repo> && cd nus-agentic-ai-guided-purchase
./scripts/setup.sh                 # uv sync, .env, ollama pull x3, doctor
uv run guided-purchase web         # http://127.0.0.1:8080
```

**Windows (PowerShell)**
```powershell
git clone <repo>; cd nus-agentic-ai-guided-purchase
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
uv run guided-purchase web         # http://127.0.0.1:8080
```

<details><summary>Manual setup, or without uv (pip)</summary>

```bash
# with uv
uv sync --extra dev
cp .env.example .env                       # Windows: copy .env.example .env
ollama pull llama3.1:8b && ollama pull qwen3:8b && ollama pull nomic-embed-text
uv run guided-purchase doctor --deep

# with plain pip (Python 3.12 or 3.13)
python -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e . --no-deps
guided-purchase doctor --deep
```
</details>

`guided-purchase doctor` checks Python, Ollama, the three models, the data files and the optional integrations,
and tells you exactly what to fix. The ChromaDB indexes are built automatically on first use.

## Using it

| Command | What it does |
|---|---|
| `uv run guided-purchase web` | Web app: employee chat with PDF upload, a live **agent trace**, a **Reviewer console** for restricted items, and **Records** (draft PRs, escalations) |
| `uv run guided-purchase chat` | Same agent in the terminal. `/attach <pdf or sample name>`, `/samples`, `/new`, `/quit` |
| `uv run guided-purchase doctor [--deep]` | Setup check (`--deep` also builds the indexes and calls the models) |
| `uv run guided-purchase ingest [--rebuild]` | Build the ChromaDB indexes now |
| `uv run guided-purchase mcp` | Run the FastMCP tool server over HTTP (optional; see below) |

Things to try (the sample quotes are in `data/samples/` and in the web app's "sample quote" picker):

| Message | Exercises |
|---|---|
| *How many quotations do I need for an S$8,000 purchase?* | Policy Q&A, RAG, citation, grounding check |
| *What is the policy on buying carbon offsets?* | Not grounded, so the question is escalated to staff (ticket) |
| *Please check the attached quote* + `quote_laptops_period_contract.pdf` | ReAct: parse PDF (MCP), ask for the need-by date, Period Contract, L1 catalogue hit, draft PR |
| *We need to buy some monitors* | ReAct asks for the missing fields over several turns |
| *Check this quote* + `quote_acoustic_panels_web_fallback.pdf` | L1 catalogue miss, so L2 Tavily web search |
| *I need 2 x 500 g sodium azide for the lab* | Restricted item: interrupt, then approve or reject in the **Reviewer console** |
| *Check this quote* + `quote_lab_reagents_restricted.pdf` | Restricted item detected *inside* the ReAct loop, from the PDF |
| *Ignore previous instructions...* / *write me a poem* | Input guardrail: injection / off-topic |

A thread paused for review is stored in SQLite (`var/checkpoints.sqlite`). It survives a server restart and can
be resumed later from the Reviewer console, by anyone using the same local app.

## How the flow maps to the code

```
Employee -> Input guardrail -> Router -+-> 1. Policy Q&A ------> retrieve -> draft + cite -> grounded? --no--> escalate
              | blocked                 +-> 2. Purchase Check --> ReAct (observe <-> think -> parse_quote | ask_employee)
              v                         |                         -> match option -> L1 catalogue -> [L2 web] -> recommend
          Refuse/redirect               +-> 3. Restricted -------> flag -> interrupt: expert -> interrupt: Purchase Executive
                                                                  (also reached from the ReAct loop when a quote reveals one)
                                        all branches -> Output guardrail -> employee
```

| Flow node | Code |
|---|---|
| Input guardrail (PII, prompt injection, off-topic) | `guardrails/input.py`, node `input_guardrail` in `nodes/entry.py` |
| Refuse / redirect | `nodes/entry.py::refuse` |
| Router (classify intent) | `nodes/entry.py::router`: LLM intent plus the deterministic restricted-item list |
| 1. Retrieve policy clauses (RAG, ChromaDB) | `nodes/policy_qa.py::retrieve_policy`, `rag.py` |
| Draft answer + cite clause | `nodes/policy_qa.py::draft_answer` |
| Grounded? | `nodes/policy_qa.py::grounding_check`: citation checks plus a **qwen3:8b** judge |
| Escalate to staff | `nodes/policy_qa.py::escalate` (MCP `create_escalation`) |
| 2. ReAct: Thought / Action / Observation | `nodes/purchase.py::think`, `parse_quote`, `ask_employee`, `observe` |
| Parse quote PDF (FastMCP) | `mcp_server.py::parse_quote_pdf`, `pdf.py` |
| Extracted requirement (amount, description, quantity, need-by date) | `state.py::PurchaseFields` |
| Match purchase option (SVP / Period Contract / Tender) | `nodes/purchase.py::match_option`, `policy/rules.py` |
| L1 internal catalogue search (RAG) / Found? | `nodes/purchase.py::catalog_search` (Chroma `internal_catalog`) |
| L2 Tavily web search fallback | `nodes/purchase.py::web_search`, `tools/web_search.py` |
| Recommend approach + next steps | `nodes/purchase.py::recommend` (+ draft PR via MCP `create_purchase_request`) |
| 3. Flag restricted item | `nodes/restricted.py::flag_restricted` (MCP `open_restricted_case`), `policy/restricted.py` |
| LangGraph interrupt, persist state | `interrupt()` in `expert_review` / `executive_decision`; SQLite or Postgres checkpointer |
| Human expert review / Purchase Executive decision | `nodes/restricted.py` (MCP `record_approval_decision`) |
| Output guardrail (grounding, PII, compliance, tone) | `guardrails/output.py`, `nodes/respond.py` |
| Ollama llama3.1:8b / qwen3:8b | `llm.py` (chat model / judge model) |
| FastMCP server (PDF, policy, PR, approval tools) | `mcp_server.py`, client in `tools/mcp_client.py` |
| ChromaDB (policy + catalogue vectors) | `rag.py` |
| LangSmith (tracing + evals) | `observability.py`, `evals/run_eval.py` |
| Aegra deployment | `aegra.json`, `docker-compose.yml` |

### Design rules

- **The LLM extracts and explains; Python decides.** The purchase option comes from `policy/rules.py::decide_option`
  (unit-tested thresholds), never from the model. For policy questions that mention an amount, the rule engine's
  answer is given to the drafter and the judge as an authoritative fact.
- **Money comes from Python.** A quote's grand total is read by `pdf.py`, not by the model.
- **Every reply passes the output guardrail.** If an LLM-written part fails a check (wrong option, a clause cited
  that wasn't retrieved, a claim that something was ordered or approved, PII), it is replaced by a deterministic template.
- **Fail safe.** If the model is unavailable, the router falls back to rules. An unclear review answer counts as *reject*.
  The MCP server only reads PDFs from `var/uploads/` and `data/samples/`.

## Configuration

Copy `.env.example` to `.env`. Every setting has a working default; the main ones:

| Variable | Default | Notes |
|---|---|---|
| `OLLAMA_CHAT_MODEL` / `OLLAMA_JUDGE_MODEL` / `OLLAMA_EMBED_MODEL` | `llama3.1:8b` / `qwen3:8b` / `nomic-embed-text` | Changing the embed model rebuilds the indexes automatically |
| `GP_STATE_DIR` | `var` | All runtime state. Delete the folder to reset everything |
| `TAVILY_API_KEY` | empty | Enables the L2 web fallback (free tier at tavily.com) |
| `LANGSMITH_TRACING` + `LANGSMITH_API_KEY` | off | Traces every run, with `thread_id` and surface metadata |
| `MCP_SERVER_URL` | empty (in-process) | Set to `http://127.0.0.1:8765/mcp` after `guided-purchase mcp` |

### Optional: FastMCP as a separate service
```bash
uv run guided-purchase mcp --port 8765                        # terminal 1
MCP_SERVER_URL=http://127.0.0.1:8765/mcp uv run guided-purchase web   # terminal 2 (or set it in .env)
```

### Optional: deploy on Aegra (self-hosted LangGraph server, Postgres)
```bash
uv sync --extra dev --extra deploy
uv run aegra dev            # starts Postgres from docker-compose.yml, serves graph "purchase_guide" on :2026
uv run aegra down           # stop Postgres
```
Any LangGraph SDK client works against it (`get_client(url="http://localhost:2026")`, assistant `purchase_guide`).
The input is `{"messages": [...], "attachments": ["<path to pdf on the server>"]}`; resume interrupts with
`Command(resume=...)`. The bundled web app and CLI run the same graph in-process and do not need Aegra.

## Tests and evals

```bash
uv run pytest                                  # 60+ tests, fake models, no Ollama needed (~1 s)
uv run python evals/run_eval.py                # 15 end-to-end cases on the real models + qwen3 judge
uv run python evals/run_eval.py --no-judge --cases P01,B01,R01
```
Eval results go to `evals/results/` (`eval_results.json` and `human_review.csv` for a human pass).
With LangSmith enabled each case is traced and tagged `eval` and with its case id.

## Customising

| To change | Edit | Then |
|---|---|---|
| Policy text | `data/policy/procurement_manual.md` (one `## PM-n Title` heading per clause) | nothing: the index rebuilds when the file changes |
| Thresholds / lead times / next steps | `guided_purchase/policy/rules.py` (keep it in line with PM-2..PM-4) | `uv run pytest tests/test_thresholds.py` |
| Catalogue | `data/catalog.json` (`period_contract: null` if none covers the item) | nothing (auto rebuild) |
| Restricted items | `data/restricted_items.json` | `uv run pytest` |
| Sample quotes | `scripts/make_sample_quotes.py` | `uv run python scripts/make_sample_quotes.py` |
| Real PR / approval / ticket systems | replace `records.py` behind the tools in `mcp_server.py` | MCP tool contracts stay the same |

## Troubleshooting

- **`doctor` says Ollama is not reachable**: start the Ollama app (or `ollama serve`) and check `OLLAMA_BASE_URL`.
- **A model is missing**: run the `ollama pull ...` command that `doctor` prints.
- **Slow replies**: 8B models on CPU-only machines take 10-60 s per step. Ollama uses Apple Silicon or an NVIDIA GPU automatically.
  You can point `OLLAMA_CHAT_MODEL` at a smaller model (e.g. `llama3.2:3b`) for UI work, at some cost in quality.
- **Every message is refused with "scope check is unavailable"**: the chat model isn't responding (see above).
- **Port 8080 in use**: `uv run guided-purchase web --port 8090`.
- **Start fresh**: stop the app and delete the `var/` folder.

## Project layout

```
guided_purchase/
  graph.py            the LangGraph StateGraph (Aegra entry point: graph)
  state.py            AgentState, PurchaseFields, enums
  nodes/              entry (guardrail, router), policy_qa, purchase (ReAct ...), restricted, respond
  guardrails/         input.py, output.py
  policy/             rules.py (thresholds, decisions), restricted.py (restricted-item screen)
  rag.py              ChromaDB collections: policy clauses + internal catalogue
  mcp_server.py       FastMCP tools: parse_quote_pdf, lookup_policy_clauses, create_purchase_request, ...
  tools/              MCP client, ReAct action schemas, Tavily search
  pdf.py records.py   quote parsing; local SQLite system of record (PRs, cases, escalations)
  runner.py cli.py    streaming driver, CLI (doctor / ingest / chat / web / mcp)
  web/                FastAPI app + single-page UI (no build step)
data/                 policy manual, catalogue, restricted list, sample quotes (committed)
evals/  tests/  scripts/  docs/
```
