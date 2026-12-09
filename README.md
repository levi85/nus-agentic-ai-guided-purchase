# Guided Purchase Advisor

A LangGraph agent that advises a procurement officer which **purchasing mode** to use for a requirement:
**Small Value Purchase** (direct), **Quotation**, **Tender**, or **Limited Procurement** (exception that needs approval).

> **Illustrative policy.** The thresholds (SVP ≤ S$10k, Quotation ≤ S$100k, Tender above) and the manual in
> `guided_purchase/policy/documents.py` are for a fictional agency. Replace both with your organisation's
> procurement manual before relying on the advice.

Design rule carried over from the course (m6/m9): **the LLM extracts and explains, Python decides.**
The mode comes from `policy/thresholds.py::decide_mode`, a pure function with unit tests. The LLM never picks it,
and the output guardrail replaces any answer that contradicts it.

## Graph

```
START → input_guardrails ──block──► reject → END
          │ allow
          ▼
        intake ◄──── ask_user (interrupt: clarify)
          │ complete       ▲
          ├──► price_research  (ReAct over catalogue tools: local or MCP, + Tavily if key)
          └──► policy_research (Chroma RAG subgraph: local or A2A)
                    ▼ (fan-in)
                 decide ──value unknown──► ask_user
                    ▼
                 review   (evidence checklist; fetches cited sections RAG missed)
                    ▼
                 approval (interrupt only when Limited Procurement / split purchase)
                    ▼
                 summarize → output_guardrails → END
```

## Where each course topic lives

| Course topic | Here |
|---|---|
| M1 ReAct / multi-step agent | `nodes/price_research.py` (tool loop + fallback search, m3_src1 idiom) |
| M2 task decomposition, RAG | parallel specialists in `graphs/advisor.py`; `policy/store.py` (Chroma + `nomic-embed-text`) |
| M3 tools, DB, MCP, web search | `tools/catalog.py` (SQLite), `services/catalog_mcp_server.py` (FastMCP), `tools/web_search.py` (Tavily) |
| M5 reflection / reasoning | `nodes/decide.py::review` (evidence checklist) |
| M5 tracing | `observability.py` (LangSmith `tracing_context` + logging callback) |
| M5 evaluation | `evals/run_eval.py` (objective checks + `qwen2.5:7b` judge + human-review CSV) |
| M6 multi-agent, A2A | `graphs/policy_research.py` subgraph; `services/policy_a2a_server.py` |
| M8 guardrails | `guardrails/input.py` (injection, blocked categories, LLM scope check), `guardrails/output.py` (consistency, overclaims, PII redaction) |
| M9 deployment (Aegra) | `aegra.json` |
| Human-in-the-loop | `interrupt()` in `ask_user` and `approval`; `Command(resume=...)` in `cli.py` |

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ,deploy for Aegra
cp .env.example .env
ollama pull llama3.1:8b && ollama pull nomic-embed-text && ollama pull qwen2.5:7b
```

The catalogue (`data/catalog.db`) and the Chroma index (`.chroma/`) are created on first use.

## Run

```bash
guided-purchase -v                  # CLI chat (or: python -m guided_purchase.cli)
pytest                              # unit + graph smoke tests, no Ollama needed
python evals/run_eval.py            # writes evals/results/{eval_results.json,human_review.csv}
python evals/run_eval.py --no-judge --cases E02,E05
```

Optional remote specialists (each in its own terminal):

```bash
python services/catalog_mcp_server.py     # http://127.0.0.1:8000/mcp
python services/policy_a2a_server.py      # http://127.0.0.1:8101
CATALOG_MCP_URL=http://127.0.0.1:8000/mcp POLICY_A2A_URL=http://127.0.0.1:8101 guided-purchase
```

Serve with Aegra (needs Docker for Postgres; see the course's `m9_src1_aegra_langgraph/01_Aegra_Setup.md`):

```bash
pip install -e ".[deploy]"
aegra dev                                 # serves graphs "advisor" and "policy_research"
```

Tracing: set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env`. Never hard-code keys.

## Extending

- **Real thresholds / manual:** edit `THRESHOLDS` in `policy/thresholds.py` and `POLICY_SECTIONS`; the tests in `tests/test_thresholds.py` pin the boundaries.
- **New mode or rule** (e.g. period contracts, framework agreements): add it to `ProcurementMode`, `decide_mode`, a policy section, and an eval case.
- **Real catalogue / spend history:** replace `tools/catalog.py` (and the MCP server) with your system; feed 12-month spend into `prior_spend_same_item_12m_sgd` instead of asking the officer.
