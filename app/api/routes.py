"""HTTP routes for ticket resolution, HITL memory gating, and dashboard data."""

import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query
from google.genai import errors as genai_errors

from app.agents.orchestrator import solve_ticket
from app.models import (
    ApprovalRequest,
    ApprovalStatus,
    CandidateLearning,
    DatapackCleanRequest,
    DatapackCleanResponse,
    HumanFixRequest,
    MekoGapItem,
    MekoGapsResponse,
    TicketRequest,
    TicketResolution,
)
from app.services.hitl_store import hitl_store
from app.services.meko_client import meko_client

router = APIRouter()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TICKETS_PATH = PROJECT_ROOT / "data" / "tickets.json"
BENCHMARK_RESULTS_PATH = PROJECT_ROOT / "benchmark_out" / "results.json"


async def _commit_learning_to_meko(
    item: CandidateLearning,
    *,
    reviewer: str,
    edited_fix: str | None = None,
    promote_to_shared: bool = True,
) -> CandidateLearning:
    """Persist an approved Candidate Learning to Meko memory and optionally promote it."""
    final_fix = (edited_fix or item.verified_fix).strip()
    memory_text = (
        f"[VERIFIED SUPPORT FIX | Source: {item.source_ticket_id}]\n"
        f"Symptom: {item.symptom}\n"
        f"Root Cause: {item.root_cause}\n"
        f"Verified Resolution: {final_fix}"
    )

    try:
        add_resp = await meko_client.memory_add(
            text=memory_text,
            agent_id=item.source_agent_id,
            conversation_id=item.source_conversation_id,
            metadata={
                "source_ticket_id": item.source_ticket_id,
                "source_agent_id": item.source_agent_id,
                "approved_by": reviewer,
                "verified": True,
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Meko memory_add failed: {exc}") from exc

    memory_id = (
        add_resp.get("memory_id")
        or add_resp.get("id")
        or (
            add_resp.get("results", [{}])[0].get("id")
            if isinstance(add_resp.get("results"), list) and add_resp["results"]
            else None
        )
    )

    promoted = False
    if promote_to_shared and memory_id:
        try:
            await meko_client.memory_promote(
                memory_ids=[memory_id],
                agent_id=item.source_agent_id,
                conversation_id=item.source_conversation_id,
            )
            promoted = True
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Meko memory_promote failed: {exc}") from exc

    item.verified_fix = final_fix
    item.status = ApprovalStatus.APPROVED
    item.meko_memory_id = memory_id
    item.promoted = promoted
    return item


@router.get("/tickets/presets")
async def list_ticket_presets() -> list[dict[str, Any]]:
    """Return synthetic Wave 1/2/3/Noise preset tickets for the Ticket Runner."""
    if not TICKETS_PATH.exists():
        return []
    return json.loads(TICKETS_PATH.read_text(encoding="utf-8"))


@router.get("/benchmark/results")
async def get_benchmark_results() -> dict[str, Any]:
    """Return Baseline vs. Meko benchmark summary and per-ticket records."""
    if not BENCHMARK_RESULTS_PATH.exists():
        return {"exists": False, "summary": {"modes": {}}, "records": []}
    payload = json.loads(BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))
    return {
        "exists": True,
        "summary": payload.get("summary", {"modes": {}}),
        "records": payload.get("records", []),
    }


@router.post("/tickets/solve", response_model=TicketResolution)
async def handle_ticket(ticket: TicketRequest):
    """Run an incoming ticket through Tier-1 triage and optional Tier-2 escalation."""
    try:
        return await solve_ticket(ticket)
    except genai_errors.APIError as exc:
        status_code = exc.code if exc.code in {429, 502, 503, 504} else 502
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/hitl/pending", response_model=list[CandidateLearning])
async def list_pending_learnings():
    """Return all Candidate Learnings awaiting human approval."""
    return hitl_store.list_by_status(ApprovalStatus.PENDING)


@router.get("/hitl/items", response_model=list[CandidateLearning])
async def list_all_learnings():
    """Return all Candidate Learnings (pending, approved, rejected), newest first."""
    return list(reversed(hitl_store.list_by_status(None)))


async def _submit_human_fix(payload: HumanFixRequest) -> CandidateLearning:
    """Create a human-authored Candidate Learning and optionally commit & promote it to Meko."""
    agent_id = "human_support_lead"
    conv_id: str | None = None
    if payload.commit_immediately:
        conv_meta: dict[str, Any] = {
            "source": "human_escalation",
            "reviewer": payload.reviewer,
        }
        msg_meta: dict[str, Any] = {
            "source_ticket_id": payload.source_ticket_id,
            "human_logged": True,
        }
        if payload.notes:
            conv_meta["notes"] = payload.notes
            msg_meta["notes"] = payload.notes

        try:
            conv_id = await meko_client.conversation_create(
                agent_id=agent_id,
                session_id=f"{payload.source_ticket_id}_{uuid.uuid4().hex[:8]}",
                title=f"[HUMAN FIX | {payload.source_ticket_id}] {payload.symptom}",
                metadata=conv_meta,
            )
            if conv_id:
                await meko_client.conversation_add_message(
                    conversation_id=conv_id,
                    agent_id=agent_id,
                    user_input=f"{payload.symptom}\nRoot Cause: {payload.root_cause}",
                    assistant_output=payload.verified_fix,
                    reasoning=f"Submitted directly by human engineer ({payload.reviewer}).",
                    plan=["human_escalation:submit_verified_fix"],
                    metadata=msg_meta,
                )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Meko conversation logging failed: {exc}") from exc

    item = hitl_store.add(
        source_ticket_id=payload.source_ticket_id,
        source_conversation_id=conv_id,
        source_agent_id=agent_id,
        symptom=payload.symptom,
        root_cause=payload.root_cause,
        verified_fix=payload.verified_fix,
    )

    if payload.commit_immediately:
        return await _commit_learning_to_meko(
            item,
            reviewer=payload.reviewer,
            promote_to_shared=payload.promote_to_shared,
        )
    return item


@router.post("/hitl/manual", response_model=CandidateLearning)
async def submit_manual_fix(payload: HumanFixRequest):
    """Submit a human-escalation fix directly into Meko memory_add and memory_promote."""
    return await _submit_human_fix(payload)


@router.post("/hitl/human-fix", response_model=CandidateLearning)
async def log_human_fix(payload: HumanFixRequest):
    """Log a human-escalated fix into the HITL queue or commit & promote it immediately."""
    return await _submit_human_fix(payload)


@router.post("/hitl/{learning_id}/approve", response_model=CandidateLearning)
async def approve_learning(learning_id: str, payload: ApprovalRequest):
    """Approve a Candidate Learning, store it in Meko memory, and optionally promote it."""
    item = hitl_store.get(learning_id)
    if not item:
        raise HTTPException(status_code=404, detail="Candidate learning not found")

    return await _commit_learning_to_meko(
        item,
        reviewer=payload.reviewer,
        edited_fix=payload.edited_fix,
        promote_to_shared=payload.promote_to_shared,
    )


@router.post("/hitl/{learning_id}/reject", response_model=CandidateLearning)
async def reject_learning(learning_id: str):
    """Reject a Candidate Learning so it is never committed to shared memory."""
    item = hitl_store.get(learning_id)
    if not item:
        raise HTTPException(status_code=404, detail="Candidate learning not found")
    item.status = ApprovalStatus.REJECTED
    return item


@router.post("/datapack/clean", response_model=DatapackCleanResponse)
async def clean_datapack(payload: DatapackCleanRequest | None = Body(default=None)):
    """Remove accumulated memories and conversations from Meko while keeping static KB docs."""
    opts = payload or DatapackCleanRequest()
    try:
        result = await meko_client.clean_datapack(
            delete_memories=opts.delete_memories,
            delete_promoted_memories=opts.delete_promoted_memories,
            delete_conversations=opts.delete_conversations,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Meko datapack cleanup failed: {exc}") from exc

    hitl_cleared = hitl_store.clear() if opts.clear_hitl else 0
    return DatapackCleanResponse(**result, hitl_cleared=hitl_cleared)


_CLOSED_GAP_STATUSES = {"resolved", "closed", "completed", "dismissed", "done"}
_GAP_LIST_KEYS = ("open_todos", "todos", "gaps", "shortfalls", "items", "results")


def _normalize_gap_item(row: dict[str, Any]) -> MekoGapItem | None:
    """Convert a raw Meko self-learning to-do/gap dict into a `MekoGapItem`, or None if closed."""
    status = str(row.get("status") or row.get("state") or "open").strip()
    if status.lower() in _CLOSED_GAP_STATUSES:
        return None

    action = str(
        row.get("action")
        or row.get("type")
        or row.get("todo_type")
        or row.get("kind")
        or row.get("id")
        or "add_context"
    ).strip()

    raw_queries = row.get("sample_queries") or row.get("queries")
    sample_queries: list[str] = []
    if isinstance(raw_queries, list):
        sample_queries = [str(q).strip() for q in raw_queries if str(q).strip()]
    elif isinstance(row.get("query"), str) and row["query"].strip():
        sample_queries = [row["query"].strip()]
    elif isinstance(row.get("examples"), list):
        for ex in row["examples"]:
            if isinstance(ex, dict):
                label = str(ex.get("label") or ex.get("query") or "").strip()
                if label:
                    cnt = ex.get("count")
                    sample_queries.append(f"{label} ({cnt}x)" if isinstance(cnt, int) else label)
            elif isinstance(ex, str) and ex.strip():
                sample_queries.append(ex.strip())

    title = str(
        row.get("title")
        or row.get("topic")
        or row.get("summary")
        or row.get("query")
        or (sample_queries[0] if sample_queries else "")
        or row.get("description")
        or action
    ).strip()
    detail = str(
        row.get("detail")
        or row.get("why")
        or row.get("reason")
        or row.get("recommendation")
        or row.get("description")
        or row.get("message")
        or ""
    ).strip()
    if detail == title:
        detail = ""

    occurrences = next(
        (
            int(row[k])
            for k in ("occurrences", "count", "shortfall_count", "frequency", "search_count", "searches")
            if isinstance(row.get(k), (int, float))
        ),
        None,
    )

    known_keys = {
        "id",
        "todo_id",
        "gap_id",
        "action",
        "type",
        "todo_type",
        "kind",
        "title",
        "topic",
        "summary",
        "detail",
        "why",
        "reason",
        "recommendation",
        "description",
        "message",
        "status",
        "state",
        "occurrences",
        "count",
        "shortfall_count",
        "frequency",
        "search_count",
        "searches",
        "sample_queries",
        "queries",
        "query",
        "examples",
    }
    extra_meta = {k: v for k, v in row.items() if k not in known_keys}
    gap_id = row.get("id") or row.get("todo_id") or row.get("gap_id")

    return MekoGapItem(
        id=str(gap_id) if gap_id is not None else None,
        action=action,
        title=title,
        detail=detail,
        status=status,
        occurrences=occurrences,
        sample_queries=sample_queries,
        metadata=extra_meta,
    )


def _build_gaps_response(raw: dict[str, Any], *, last: int | None) -> MekoGapsResponse:
    """Normalize Meko `selflearning_status` tool output into `MekoGapsResponse`."""
    raw_items: list[Any] = []
    for key in _GAP_LIST_KEYS:
        candidate = raw.get(key)
        if isinstance(candidate, list):
            raw_items = candidate
            break

    gaps: list[MekoGapItem] = []
    for entry in raw_items:
        if isinstance(entry, dict):
            item = _normalize_gap_item(entry)
            if item is not None:
                gaps.append(item)
        elif isinstance(entry, str) and entry.strip():
            gaps.append(MekoGapItem(title=entry.strip()))

    summary = {k: v for k, v in raw.items() if k not in _GAP_LIST_KEYS}
    window_days = raw.get("window_days") or raw.get("last") or last
    return MekoGapsResponse(
        available=True,
        datapack_id=raw.get("datapack_id") or meko_client._resolved_datapack_id,
        window_days=int(window_days) if isinstance(window_days, (int, float)) else None,
        open_count=len(gaps),
        gaps=gaps,
        summary=summary,
        raw=raw,
    )


@router.get("/meko/gaps", response_model=MekoGapsResponse)
async def get_meko_gaps(last: int | None = Query(default=None, ge=1, le=90)):
    """Surface open Meko self-learning knowledge gaps via `selflearning_status`."""
    try:
        raw = await meko_client.selflearning_status(last=last)
    except Exception as exc:
        msg = str(exc)
        lowered = msg.lower()
        if any(token in lowered for token in ("not found", "unknown tool", "disabled", "not enabled")):
            return MekoGapsResponse(
                available=False,
                datapack_id=meko_client._resolved_datapack_id,
                window_days=last,
                error=msg,
            )
        raise HTTPException(status_code=502, detail=f"Meko selflearning_status failed: {msg}") from exc

    return _build_gaps_response(raw, last=last)