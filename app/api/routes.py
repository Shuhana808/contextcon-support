"""HTTP routes for ticket resolution and Human-in-the-Loop (HITL) memory gating."""

from fastapi import APIRouter, HTTPException
from google.genai import errors as genai_errors

from app.agents.orchestrator import solve_ticket
from app.models import (
    ApprovalRequest,
    ApprovalStatus,
    CandidateLearning,
    TicketRequest,
    TicketResolution,
)
from app.services.hitl_store import hitl_store
from app.services.meko_client import meko_client

router = APIRouter()


@router.post("/tickets/solve", response_model=TicketResolution)
async def handle_ticket(ticket: TicketRequest):
    """Run an incoming ticket through Tier-1 triage and optional Tier-2 escalation."""
    try:
        return await solve_ticket(ticket)
    except genai_errors.APIError as exc:
        status_code = exc.code if exc.code in {429, 502, 503, 504} else 502
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc


@router.get("/hitl/pending", response_model=list[CandidateLearning])
async def list_pending_learnings():
    """Return all Candidate Learnings awaiting human approval."""
    return hitl_store.list_by_status(ApprovalStatus.PENDING)


@router.post("/hitl/{learning_id}/approve", response_model=CandidateLearning)
async def approve_learning(learning_id: str, payload: ApprovalRequest):
    """Approve a Candidate Learning, store it in Meko memory, and optionally promote it."""
    item = hitl_store.get(learning_id)
    if not item:
        raise HTTPException(status_code=404, detail="Candidate learning not found")

    final_fix = payload.edited_fix or item.verified_fix
    memory_text = (
        f"[VERIFIED SUPPORT FIX | Source: {item.source_ticket_id}]\n"
        f"Symptom: {item.symptom}\n"
        f"Root Cause: {item.root_cause}\n"
        f"Verified Resolution: {final_fix}"
    )

    # 1. Commit approved fix to Meko memory
    add_resp = await meko_client.memory_add(
        text=memory_text,
        agent_id=item.source_agent_id,
        conversation_id=item.source_conversation_id,
        metadata={
            "source_ticket_id": item.source_ticket_id,
            "approved_by": payload.reviewer,
            "verified": True,
        },
    )

    memory_id = (
        add_resp.get("memory_id")
        or add_resp.get("id")
        or (add_resp.get("results", [{}])[0].get("id") if isinstance(add_resp.get("results"), list) and add_resp["results"] else None)
    )

    # 2. Promote into the datapack's shared knowledge layer so every agent sees it
    promoted = False
    if payload.promote_to_shared and memory_id:
        await meko_client.memory_promote(
            memory_ids=[memory_id],
            agent_id=item.source_agent_id,
            conversation_id=item.source_conversation_id,
        )
        promoted = True

    item.verified_fix = final_fix
    item.status = ApprovalStatus.APPROVED
    item.meko_memory_id = memory_id
    item.promoted = promoted
    return item


@router.post("/hitl/{learning_id}/reject", response_model=CandidateLearning)
async def reject_learning(learning_id: str):
    """Reject a Candidate Learning so it is never committed to shared memory."""
    item = hitl_store.get(learning_id)
    if not item:
        raise HTTPException(status_code=404, detail="Candidate learning not found")
    item.status = ApprovalStatus.REJECTED
    return item