# `Never Solve It Twice — Multi-Agent Support with Shared Memory`

> **Meko ContextCon Hackathon — Challenge 02: Agentic Support**
>
> A two-tier multi-agent customer support system backed by **Meko Context Engine** (on YugabyteDB) with collective memory, a **Human-in-the-Loop (HITL) approval gate**, full **Decision Traces**, and a reproducible **36-ticket Baseline vs. Meko benchmark**.

---

## Problem Statement

Most AI support agents start from zero on every ticket. When an agent or engineer solves a subtle bug, that fix remains trapped inside one chat thread or someone's head. Every repeat customer pays the same latency penalty, and every repeat ticket burns tokens re-investigating a known root cause.

**Never Solve It Twice** eliminates repeat investigation by connecting two specialized agents to a single governed **Meko datapack**:

1. **Search before solving:** Tier-1 (`tier1_triage_agent`) queries Meko (`context_search`) across verified memories, past conversations, and product docs before doing any heavy reasoning.
2. **Learn from every fix & human escalation:** Novel issues escalate to Tier-2 (`tier2_specialist_agent`), which diagnoses the root cause and drafts a structured **Candidate Learning**.
3. **Human-in-the-Loop (HITL) Memory Gate:** A support lead reviews, edits, or rejects Candidate Learnings. Only approved fixes call `memory_add` and `memory_promote`, keeping collective memory accurate and noise-free.
4. **Prove it with traces & benchmarks:** Every resolution logs its reasoning plan, token spend (`track_token_usage`), and reused memory IDs, alongside an automated 36-ticket benchmark comparing Baseline vs. Meko Shared Memory.

---

## Architecture

```text
Incoming Ticket
      │
      ▼
┌─────────────────────────────────┐
│ Tier-1 Triage Agent (Agent A)   │──► context_search (Meko Datapack)
└─────────────────────────────────┘           │
      │                                       │
      ├── High-confidence match ──────────────┼──► Resolve in 1 step + Decision Trace
      │   (bypass Agent B & HITL)             │    (reused_memory_ids, token savings)
      │                                       │
      ▼ Cache miss / novel issue              │
┌─────────────────────────────────┐           │
│ Tier-2 Specialist (Agent B)     │           │
│ 1. Deep root-cause diagnosis    │           │
│ 2. Customer reply + fix draft   │           │
└─────────────────────────────────┘           │
      │                                       │
      ▼ Candidate Learning                    │
┌─────────────────────────────────┐           │
│ Human-in-the-Loop (HITL) Gate   │           │
│ Approve / Edit / Reject         │───────────┴──► memory_add + memory_promote
└─────────────────────────────────┘                (shared across all agents)
```

---

## Meko Features Used

| Meko MCP Tool | Role in This System |
|---|---|
| `context_search` | Single-call hybrid retrieval across verified memories, knowledge base, and past conversations (`force_source="knowledge_base"` in Baseline mode) |
| `memory_add` | Commits human-approved root-cause fixes as durable memories |
| `memory_promote` | Promotes approved fixes into the datapack's shared knowledge layer so every agent can reuse them |
| `conversation_create` | Creates a tracked container per support ticket for trace attribution |
| `conversation_add_message` | Persists ticket turns along with each agent's `plan`, `reasoning`, and `reused_memory_ids` |
| `track_token_usage` | Attributes exact LLM input/output tokens per agent turn to Meko observability |
| **Knowledge Base** | Hosts static product documentation (`data/kb/payments_platform_kb.md`) |

---

## Project Structure

```text
contextcon-support/
├── .env.example
├── requirements.txt
├── README.md
├── app/
│   ├── main.py                      # FastAPI entrypoint (/health, /api/*)
│   ├── config.py                    # Environment settings & triage confidence threshold
│   ├── models.py                    # Pydantic schemas (Ticket, Trace, Metrics, HITL)
│   ├── api/
│   │   └── routes.py                # Ticket solving & HITL approve/reject endpoints
│   ├── agents/
│   │   └── orchestrator.py          # Agent A -> Agent B orchestration & Baseline toggle
│   └── services/
│       ├── meko_client.py           # Async Streamable HTTP MCP client for Meko
│       ├── llm_client.py            # Structured JSON LLM wrapper with token accounting
│       └── hitl_store.py            # Pending candidate learning review queue
├── data/
│   ├── kb/
│   │   └── payments_platform_kb.md  # Static product docs uploaded to Meko KB
│   └── tickets.json                 # 36-ticket synthetic dataset (4 waves)
└── scripts/
    └── run_benchmark.py             # Baseline vs. Meko runner (JSON, CSV, Markdown)
```

---

## Quick Start

### 1. Prerequisites
- Python 3.11+
- A **Meko** account with an API key (**Settings -> API Keys**) and a created **Datapack ID**
- A **Google Gemini** API key

### 2. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Environment

```bash
cp .env.example .env
```

Edit `.env`:

```env
MEKO_MCP_URL=[https://mcp.mekodata.ai/mcp](https://mcp.mekodata.ai/mcp)
MEKO_API_KEY=your_meko_api_key
MEKO_DATAPACK_ID=your_datapack_id

GEMINI_API_KEY=your_gemini_api_key
LLM_MODEL=gemini-3.5-flash-lite
```

### 4. Upload the Base Knowledge Base

Upload `data/kb/payments_platform_kb.md` into your Meko datapack (**Datapack -> Knowledge Base -> Upload**) and wait for indexing status to reach `completed`.

### 5. Start the FastAPI Server

```bash
uvicorn app.main:app --port 8000 --reload
```

Verify the service is running:

```bash
curl [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
```

---

## Live Demo: Agent B -> HITL Gate -> Agent A Reuse

Run these three requests to observe cross-agent learning end to end:

```bash
# 1. Novel ticket -> Agent A misses, escalates to Agent B, returns candidate_learning_id
curl -X POST [http://127.0.0.1:8000/api/tickets/solve](http://127.0.0.1:8000/api/tickets/solve) \
  -H "Content-Type: application/json" \
  -d '{
    "ticket_id": "DEMO-001",
    "subject": "EU Visa 3DS2 timeouts after payments-sdk v2.14.0",
    "body": "All EEA Visa transactions fail with ERR_3DS_TIMEOUT 5 seconds into the 3DS challenge after upgrading to v2.14.0."
  }'

# 2. Approve the candidate fix (replace learn_xxxxxxxx) -> calls memory_add + memory_promote
curl -X POST [http://127.0.0.1:8000/api/hitl/learn_xxxxxxxx/approve](http://127.0.0.1:8000/api/hitl/learn_xxxxxxxx/approve) \
  -H "Content-Type: application/json" \
  -d '{"reviewer": "support_lead", "promote_to_shared": true}'

# 3. Paraphrased / multilingual repeat -> Agent A resolves in 1 step citing the reused memory
curl -X POST [http://127.0.0.1:8000/api/tickets/solve](http://127.0.0.1:8000/api/tickets/solve) \
  -H "Content-Type: application/json" \
  -d '{
    "ticket_id": "DEMO-002",
    "language": "tr",
    "subject": "SDK 2.14 sonrası Avrupa kartlarında 3DS zaman aşımı",
    "body": "payments-sdk v2.14.0 güncellemesinden sonra Avrupa Visa ödemeleri 5 saniye içinde ERR_3DS_TIMEOUT veriyor."
  }'
```

---

## Synthetic Dataset (36 Tickets)

`data/tickets.json` models a technical payments platform (**PayFlow**) across 5 root-cause incident clusters plus negative controls:

| Wave | Count | Description | Expected Behavior (Meko Mode) |
|---|---:|---|---|
| **Wave 1 (First Encounter)** | 5 | 5 novel bugs absent from static KB (EU 3DS timeout, webhook HMAC rotation 401, Safari 18 Apple Pay `InvalidAccessError`, cross-border SEPA hold, idempotency 409) | Agent A misses -> Agent B diagnoses -> HITL approves -> promoted to Meko |
| **Wave 2 (Paraphrased Repeats)** | 15 | 3 differently worded English tickets per cluster | Agent A hits `context_search` -> resolves on Tier-1 in 1 LLM call |
| **Wave 3 (Multilingual Variants)** | 10 | 2 non-English repeats per cluster (Turkish, German, Spanish, French) | Cross-language semantic retrieval -> resolved on Tier-1 in customer's language |
| **Noise (Negative Controls)** | 6 | Unrelated requests sharing superficial keywords (VAT invoices, PCI AoC, rate limits, IP allowlist, GBP settlement, dispute export) | Agent A rejects unrelated memories and escalates cleanly (0% false positives) |

---

## Running the Benchmark

Ensure the FastAPI server is running against a **fresh datapack** (with only `payments_platform_kb.md` uploaded, no prior promoted memories), then run:

```bash
python scripts/run_benchmark.py \
  --tickets data/tickets.json \
  --out-dir benchmark_out \
  --modes both
```

The script runs **Baseline Mode** (`use_shared_memory=false`, static KB only) first, followed by **Meko Shared Memory Mode** (`use_shared_memory=true`, auto-approving Wave 1 fixes through `/api/hitl/{id}/approve`).

Generated artifacts in `benchmark_out/`:
- `report.md` — Formatted comparison tables (Baseline vs. Meko, Repeat-Only, and First-Time vs. Repeat)
- `results.json` — Complete summary plus per-ticket traces and metrics
- `results.csv` — Flat tabular export for plotting charts

---

## Benchmark Results

> *Run `python scripts/run_benchmark.py` and replace the table below with the output from `benchmark_out/report.md`.*

| Metric | Baseline (No Shared Memory) | Meko Shared Memory | Change |
|---|---:|---:|---:|
| Total Tokens | _TBD_ | _TBD_ | _TBD_ |
| Avg Tokens / Ticket | _TBD_ | _TBD_ | _TBD_ |
| Avg Latency (ms) | _TBD_ | _TBD_ | _TBD_ |
| Avg LLM Calls / Ticket | _TBD_ | _TBD_ | _TBD_ |
| Tier-1 Deflection Rate | _TBD_ | _TBD_ | — |
| Noise False-Positive Rate | _TBD_ | _TBD_ | — |

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health check |
| `POST` | `/api/tickets/solve` | Run a ticket through Agent A (and Agent B on miss); returns resolution, usage metrics, and Decision Trace |
| `GET` | `/api/hitl/pending` | List Candidate Learnings awaiting human approval |
| `POST` | `/api/hitl/{learning_id}/approve` | Approve (optionally edit) a Candidate Learning and commit via `memory_add` + `memory_promote` |
| `POST` | `/api/hitl/{learning_id}/reject` | Reject a Candidate Learning so it does not pollute shared memory |

---

## License

MIT