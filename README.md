# Never Solve It Twice — Multi-Agent Support with Shared Memory

> **Meko ContextCon Hackathon — Challenge 02: Agentic Support**
>
> A two-tier multi-agent customer support system backed by **Meko Context Engine** (on YugabyteDB) with collective memory, a **Human-in-the-Loop (HITL) approval gate**, direct **human-escalation fix capture**, **Meko self-learning knowledge gaps**, an interactive **Support & Benchmark Dashboard**, full **Decision Traces**, and a reproducible **36-ticket Baseline vs. Meko benchmark**.

---

## Problem Statement

Most AI support agents start from zero on every ticket. When an agent or engineer solves a subtle bug, that fix remains trapped inside one chat thread or someone's head. Every repeat customer pays the same latency penalty, and every repeat ticket burns tokens re-investigating a known root cause.

**Never Solve It Twice** eliminates repeat investigation by connecting two specialized agents and human support engineers to a single governed **Meko datapack**:

1. **Search before solving:** Tier-1 (`tier1_triage_agent`) queries Meko (`context_search` + `knowledgebase_search` backfill) across verified memories, past conversations, and static product docs before doing any heavy reasoning.
2. **Learn from every agent & human resolution:** Novel issues escalate to Tier-2 (`tier2_specialist_agent`), which diagnoses the root cause and drafts a structured **Candidate Learning**. Human engineers can also submit fixes directly from human escalations via `POST /api/hitl/manual` (or `+ Log Human Fix` in the dashboard) so agents learn from people as well as from other agents.
3. **Human-in-the-Loop (HITL) Memory Gate:** A support lead reviews, edits, or rejects Candidate Learnings. Only approved fixes call `memory_add` and `memory_promote`, keeping collective memory accurate and noise-free.
4. **Surface what docs are still missing:** `GET /api/meko/gaps` wraps Meko's `selflearning_status` tool to highlight open knowledge gaps and weak-search examples directly in the dashboard, with one-click handoff into `+ Log Human Fix`.
5. **Prove it with traces & benchmarks:** Every resolution logs its reasoning plan, token spend (`track_token_usage`), and exact `reused_memory_ids`, backed by an automated 36-ticket benchmark comparing Baseline vs. Meko Shared Memory.

---


## Architecture

```text
Incoming Ticket
      │
      ▼
┌─────────────────────────────────┐
│ Tier-1 Triage Agent (Agent A)   │──► context_search + knowledgebase_search
└─────────────────────────────────┘           │
      │                                       │
      ├── High-confidence match ──────────────┼──► Resolve in 1 LLM call + Decision Trace
      │   (bypass Agent B & HITL)             │    (handled_by, reused_memory_ids, tokens)
      │                                       │
      ▼ Cache miss / novel issue              │
┌─────────────────────────────────┐           │
│ Tier-2 Specialist (Agent B)     │           │
│ 1. Deep root-cause diagnosis    │           │
│ 2. Customer reply + fix draft   │           │
└─────────────────────────────────┘           │
      │                                       │
      ▼ Candidate Learning                    │   Human Escalation Fix
┌─────────────────────────────────┐           │   (POST /api/hitl/manual)
│ Human-in-the-Loop (HITL) Gate   │◄──────────┼───────────────────────┘
│ Approve / Edit / Reject         │───────────┴──► memory_add + memory_promote
└─────────────────────────────────┘                (shared across all agents)
                                                          │
                                                          ▼
                                             selflearning_status (/api/meko/gaps)
                                             flags remaining open doc gaps
```

---

## Meko Features Used

| Meko MCP Tool | Role in This System |
|---|---|
| `context_search` | Single-call hybrid retrieval across verified memories, knowledge base, and past conversations (`force_source="knowledge_base"` in Baseline mode) |
| `knowledgebase_search` | Hybrid KB backfill when `context_search` drops promoted memories or paraphrased KB matches |
| `memory_add` | Commits human-approved Agent B fixes and manual human-escalation fixes as durable memories |
| `memory_promote` | Promotes approved fixes into the datapack's shared knowledge layer so every agent can reuse them |
| `conversation_create` | Creates a tracked container per ticket, human escalation, or admin operation for trace attribution |
| `conversation_add_message` | Persists ticket turns along with each agent's `plan`, `reasoning`, and `reused_memory_ids` |
| `track_token_usage` | Attributes exact LLM input/output tokens per agent turn to Meko observability |
| `selflearning_status` | Reads search-match quality and open knowledge gaps/to-dos surfaced in `GET /api/meko/gaps` and the dashboard |
| `memory_get_all` / `memory_delete_by_id` | Enumerates and deletes regular and promoted memories during `POST /api/datapack/clean` without touching static KB docs |
| `conversation_list` / `conversation_delete` | Cleans up accumulated ticket conversations during datapack reset and temporary admin conversations |
| `datapack_search` / `datapack_list` | Resolves a configured datapack name in `MEKO_DATAPACK_ID` to its UUID automatically |
| **Knowledge Base** | Hosts static product documentation (`data/kb/payments_platform_kb.md`), preserved across datapack resets |

---

## Project Structure

```text
contextcon-support/
├── .env.example
├── requirements.txt
├── README.md
├── app/
│   ├── main.py                      # FastAPI entrypoint (/, /health, /api/*, MCP lifespan)
│   ├── config.py                    # Environment settings & triage confidence threshold
│   ├── models.py                    # Pydantic schemas (Ticket, Trace, HITL, Gaps, Cleanup)
│   ├── api/
│   │   └── routes.py                # Ticket solve, HITL approve/reject/manual, gaps & cleanup APIs
│   ├── agents/
│   │   └── orchestrator.py          # Agent A -> Agent B orchestration & Baseline toggle
│   ├── services/
│   │   ├── meko_client.py           # Persistent Streamable HTTP MCP client for Meko
│   │   ├── llm_client.py            # Structured JSON Gemini LLM wrapper with rate limiting & retries
│   │   └── hitl_store.py            # In-memory HITL review queue
│   └── static/
│       └── index.html               # Support Workspace + Benchmark & Traces dashboard
├── benchmark_out/
│   ├── report.md                    # Generated Baseline vs. Meko benchmark summary
│   ├── results.json                 # Full summary + 72 per-ticket records
│   └── results.csv                  # Flat tabular export of all 72 runs
├── data/
│   ├── kb/
│   │   └── payments_platform_kb.md  # Static product docs uploaded to Meko KB
│   └── tickets.json                 # 36-ticket synthetic dataset (4 waves)
├── scripts/
│   └── run_benchmark.py             # Baseline vs. Meko runner with retry & --resume support
└── tests/
    ├── test_hitl_manual.py          # Unit tests for POST /api/hitl/manual & /human-fix
    ├── test_clean_datapack_and_ui.py# Unit tests for clean_datapack & dashboard layout/modal
    └── test_meko_gaps.py            # Unit tests for selflearning_status & GET /api/meko/gaps
```

---

## Quick Start

### 1. Prerequisites
- Python 3.11+
- A **Meko** account with an API key (**Settings -> API Keys**) and a created **Datapack** (UUID or name)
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
MEKO_MCP_URL=https://mcp.mekodata.ai/mcp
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

Open the interactive dashboard at `http://127.0.0.1:8000/` or verify liveness:

```bash
curl http://127.0.0.1:8000/health
```

---

## Operations & Benchmark Dashboard

Served directly at `http://127.0.0.1:8000/` (`app/static/index.html`) with two views:

- **Support Workspace:**
  - **Ticket Runner** (left): Toggle **Meko Shared Memory** vs. **Baseline (Static KB)**, filter and load any of the 36 preset tickets (`Wave 1`, `Wave 2`, `Wave 3`, `Noise`) or craft custom tickets, with the primary **Run Ticket** CTA visible above the fold.
  - **Memory Gate (HITL)** (sticky right column): Review, edit, approve, or reject Tier-2 candidate fixes (**Pending Review** & **Decisions**), log fixes directly from human escalations (**+ Log Human Fix** -> `POST /api/hitl/manual`), and inspect open Meko self-learning to-dos (**Knowledge Gaps** -> `GET /api/meko/gaps`) with one-click **+ Fill via Human Fix** pre-fill.
  - **Live Ticket Resolution** (directly below Memory Gate): Displays `handled_by`, `llm_calls` (singular/plural), `total_tokens`, exact `reused_memory_ids` badges, formatted inline code in replies, and a side-by-side comparison with the previous run to contrast Tier-2 escalations against Tier-1 hits on the same screen.
- **Benchmark & Traces:**
  - KPI cards and SVG comparison bar charts for **Overall**, **Repeat (W2+W3)**, and **First-Time (W1)** slices loaded from `benchmark_out/results.json`.
  - **Open Knowledge Gaps (Meko Self-Learning)** panel displaying match quality and open shortfall queries.
  - Filterable **Decision Traces** inspector across live and benchmark runs, with memory-ID cross-filtering.
- **Clean Datapack** (header action): Protected by an in-page confirmation modal; removes unpromoted memories, promoted memories, conversations, and the local HITL queue while preserving `payments_platform_kb.md`.

---

## Live Demo: Cross-Agent & Human-to-Agent Learning

Run these requests to observe Agent B -> HITL -> Agent A reuse, direct human-escalation learning, and Meko gap detection:

```bash
# 1. Novel ticket -> Agent A misses, escalates to Agent B, returns candidate_learning_id
curl -X POST http://127.0.0.1:8000/api/tickets/solve \
  -H "Content-Type: application/json" \
  -d '{
    "ticket_id": "DEMO-001",
    "subject": "EU Visa 3DS2 timeouts after payments-sdk v2.14.0",
    "body": "All EEA Visa transactions fail with ERR_3DS_TIMEOUT 5 seconds into the 3DS challenge after upgrading to v2.14.0."
  }'

# 2. Approve the candidate fix (replace learn_xxxxxxxx) -> calls memory_add + memory_promote
curl -X POST http://127.0.0.1:8000/api/hitl/learn_xxxxxxxx/approve \
  -H "Content-Type: application/json" \
  -d '{"reviewer": "support_lead", "promote_to_shared": true}'

# 3. Paraphrased / multilingual repeat -> Agent A resolves in 1 call citing reused_memory_ids
curl -X POST http://127.0.0.1:8000/api/tickets/solve \
  -H "Content-Type: application/json" \
  -d '{
    "ticket_id": "DEMO-002",
    "language": "tr",
    "subject": "SDK 2.14 sonrası Avrupa kartlarında 3DS zaman aşımı",
    "body": "payments-sdk v2.14.0 güncellemesinden sonra Avrupa Visa ödemeleri 5 saniye içinde ERR_3DS_TIMEOUT veriyor."
  }'

# 4. Human engineer submits an escalation fix directly into memory_add + memory_promote
curl -X POST http://127.0.0.1:8000/api/hitl/manual \
  -H "Content-Type: application/json" \
  -d '{
    "source_ticket_id": "ESC-402",
    "reviewer": "eng_alice",
    "symptom": "Webhook 401 ERR_SIG_MISMATCH during secret rotation",
    "root_cause": "Middleware parses and re-serializes JSON before verifying the HMAC signature",
    "verified_fix": "Verify the PayFlow-Signature HMAC against the raw request body bytes and check both active and previous signing secrets during rotation.",
    "promote_to_shared": true
  }'

# 5. Inspect open Meko self-learning knowledge gaps
curl http://127.0.0.1:8000/api/meko/gaps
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

The script runs **Baseline Mode** (`use_shared_memory=false`, static KB only) first, followed by **Meko Shared Memory Mode** (`use_shared_memory=true`, auto-approving Wave 1 fixes through `/api/hitl/{id}/approve` and rejecting Noise candidates). Pass `--resume` to resume an interrupted run from `benchmark_out/results.json`.

Generated artifacts in `benchmark_out/`:
- `report.md` — Formatted comparison tables (Baseline vs. Meko, Repeat-Only, and First-Time vs. Repeat)
- `results.json` — Complete summary plus per-ticket traces and metrics
- `results.csv` — Flat tabular export for plotting charts

---

## Benchmark Results

Results from the 36-ticket benchmark run (see [`benchmark_out/report.md`](benchmark_out/report.md), [`benchmark_out/results.json`](benchmark_out/results.json), and [`benchmark_out/results.csv`](benchmark_out/results.csv)):

### 1. Baseline vs. Meko Shared Memory (All Tickets)

| Metric | Baseline (No Shared Memory) | Meko Shared Memory | Change |
|---|---:|---:|---:|
| Total Tokens | 72,849 | 49,031 | -32.7% |
| Avg Tokens / Ticket | 2023.6 | 1362.0 | -32.7% |
| Avg Latency (ms) | 45240.8 | 25145.8 | -44.4% |
| Avg LLM Calls / Ticket | 3 | 1.61 | -46.3% |
| Tier-1 Deflection Rate | 0.0% | 69.4% | — |
| Noise False-Positive Rate | 0.0% | 0.0% | — |

### 2. Repeat Tickets Only (Wave 2 + Wave 3)

| Metric | Baseline Repeat | Meko Repeat | Change |
|---|---:|---:|---:|
| Avg Tokens / Repeat Ticket | 2030.2 | 1058.4 | -47.9% |
| Avg Latency (ms) | 45455.4 | 16573.5 | -63.5% |
| Avg LLM Calls | 3 | 1 | -66.7% |
| Tier-1 Deflection Rate | 0.0% | 100.0% | — |

### 3. First-Time vs. Repeat Resolution (Inside Meko Mode)

| Metric | First-Time (Wave 1) | Repeat (Wave 2 & 3) | Improvement |
|---|---:|---:|---:|
| Avg Tokens | 2199.8 | 1058.4 | -51.9% |
| Avg Latency (ms) | 44886.8 | 16573.5 | -63.1% |
| Avg LLM Calls | 3 | 1 | -66.7% |
| Avg Agent Steps | 5 | 2 | -60.0% |

---

## Testing

Run the unit test suite (covers `POST /api/hitl/manual`, `POST /api/datapack/clean`, `GET /api/meko/gaps`, and dashboard markup with mocked Meko MCP calls):

```bash
python -m unittest discover -s tests -v
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serve the single-page Support Workspace and Benchmark & Traces dashboard |
| `GET` | `/health` | Service liveness check |
| `GET` | `/api/tickets/presets` | Return the 36 synthetic preset tickets (`data/tickets.json`) |
| `POST` | `/api/tickets/solve` | Run a ticket through Agent A (and Agent B on miss); returns resolution, usage metrics, and Decision Trace |
| `GET` | `/api/hitl/pending` | List Candidate Learnings awaiting human approval |
| `GET` | `/api/hitl/items` | List all Candidate Learnings (pending, approved, rejected), newest first |
| `POST` | `/api/hitl/{learning_id}/approve` | Approve (optionally edit) a Candidate Learning and commit via `memory_add` + `memory_promote` |
| `POST` | `/api/hitl/{learning_id}/reject` | Reject a Candidate Learning so it does not pollute shared memory |
| `POST` | `/api/hitl/manual` | Submit a human engineer's escalation fix directly via `memory_add` + `memory_promote` (also aliased at `/api/hitl/human-fix`) |
| `GET` | `/api/meko/gaps` | Surface open Meko self-learning knowledge gaps via `selflearning_status` (optional `?last=<1..90>` days) |
| `GET` | `/api/benchmark/results` | Return the latest Baseline vs. Meko benchmark summary and per-ticket records |
| `POST` | `/api/datapack/clean` | Remove accumulated regular/promoted memories, conversations, and local HITL items while preserving static KB docs |

---

## License

MIT
