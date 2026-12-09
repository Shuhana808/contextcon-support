"""Two-tier support ticket orchestration across Agent A (triage) and Agent B (specialist)."""

import json
import time
from typing import Any

from app.config import settings
from app.models import DecisionTrace, TicketRequest, TicketResolution, UsageMetrics
from app.services.hitl_store import hitl_store
from app.services.llm_client import llm_client
from app.services.meko_client import meko_client

AGENT_A_ID = "tier1_triage_agent"
AGENT_B_ID = "tier2_specialist_agent"

TRIAGE_SYSTEM_PROMPT = """You are Tier-1 Support Triage Agent (Agent A).
Review the incoming ticket and the retrieved Meko context (memories, knowledge_base, conversations).
Only resolve on Tier-1 if a verified memory or KB entry directly matches the root cause.
Do NOT guess or reuse unrelated fixes. Reply in the customer's language.

Return strict JSON:
{
  "can_resolve": boolean,
  "confidence": float (0.0 to 1.0),
  "reused_memory_ids": ["id or metadata_filters.memory_id of any matched memory/KB entry"],
  "reasoning": "brief explanation of why you resolved or escalated",
  "answer": "customer-facing reply if can_resolve is true, else empty string"
}"""

SPECIALIST_DIAGNOSIS_PROMPT = """You are Tier-2 Support Specialist Agent (Agent B).
Tier-1 could not resolve this ticket from existing memory.
Analyze the ticket deeply, identify the technical root cause, and draft a remediation plan.

Return strict JSON:
{
  "symptom": "concise normalized symptom signature",
  "root_cause": "concrete technical root cause",
  "diagnostic_steps": ["step 1", "step 2", "step 3"]
}"""

SPECIALIST_RESOLUTION_PROMPT = """You are Tier-2 Support Specialist Agent (Agent B).
Using the diagnosis below, write:
1. A clear customer-facing resolution in the customer's language.
2. A concise, reusable runbook fix (in English) that future agents can apply immediately.

Return strict JSON:
{
  "customer_answer": "full helpful response to the customer",
  "verified_fix": "reusable fix summary with exact steps/versions/workarounds"
}"""


def _extract_hits(search_resp: dict[str, Any]) -> tuple[list[dict], list[dict], str]:
    """Normalize memory hits, knowledge base hits, and match quality from Meko search output."""
    memories = search_resp.get("memory", {}).get("results", []) if isinstance(search_resp.get("memory"), dict) else search_resp.get("memories", [])
    kb = search_resp.get("knowledge_base", {}).get("results", []) if isinstance(search_resp.get("knowledge_base"), dict) else search_resp.get("knowledge_base", [])
    match_quality = search_resp.get("match_quality", "unknown")
    return memories or [], kb or [], match_quality


async def solve_ticket(ticket: TicketRequest) -> TicketResolution:
    """Resolve a support ticket via Tier-1 retrieval or escalate to Tier-2 and HITL."""
    started = time.perf_counter()
    metrics = UsageMetrics()
    plan: list[str] = []

    # 1. Open a Meko conversation container for trace attribution
    conv_id = await meko_client.conversation_create(
        agent_id=AGENT_A_ID,
        session_id=ticket.ticket_id,
        title=f"[{ticket.ticket_id}] {ticket.subject}",
        metadata={
            "customer_id": ticket.customer_id,
            "language": ticket.language,
            "mode": "meko_shared" if ticket.use_shared_memory else "baseline",
        },
    )

    # 2. Search before solving (Baseline restricts to static KB only)
    force_source = None if ticket.use_shared_memory else "knowledge_base"
    plan.append(f"agent_a:context_search(force_source={force_source or 'auto'})")
    search_resp = await meko_client.context_search(
        query=f"{ticket.subject}\n{ticket.body}",
        agent_id=AGENT_A_ID,
        conversation_id=conv_id,
        limit=5,
        force_source=force_source,
    )
    memories, kb_hits, match_quality = _extract_hits(search_resp)

    # 3. Tier-1 Triage decision
    triage_prompt = json.dumps(
        {
            "ticket": ticket.model_dump(),
            "meko_match_quality": match_quality,
            "retrieved_memories": memories,
            "retrieved_knowledge_base": kb_hits,
        },
        ensure_ascii=False,
    )
    triage_res = await llm_client.chat_json(TRIAGE_SYSTEM_PROMPT, triage_prompt)
    metrics.input_tokens += triage_res.input_tokens
    metrics.output_tokens += triage_res.output_tokens
    metrics.total_tokens += triage_res.total_tokens
    metrics.llm_calls += 1

    if conv_id:
        await meko_client.track_token_usage(
            conversation_id=conv_id,
            name="tier1_triage",
            input_tokens=triage_res.input_tokens,
            output_tokens=triage_res.output_tokens,
            model=settings.llm_model,
        )

    can_resolve = bool(triage_res.data.get("can_resolve")) and (
        float(triage_res.data.get("confidence", 0.0)) >= settings.triage_min_memory_score
    )

    if can_resolve:
        answer = triage_res.data["answer"]
        reused_ids = triage_res.data.get("reused_memory_ids", [])
        reasoning = triage_res.data.get("reasoning", "Resolved using shared memory.")
        plan.append("agent_a:resolve_from_shared_memory")

        if conv_id:
            await meko_client.conversation_add_message(
                conversation_id=conv_id,
                agent_id=AGENT_A_ID,
                user_input=f"{ticket.subject}\n{ticket.body}",
                assistant_output=answer,
                reasoning=reasoning,
                plan=plan,
                metadata={"reused_memory_ids": reused_ids, "escalated": False},
            )

        metrics.latency_ms = int((time.perf_counter() - started) * 1000)
        return TicketResolution(
            ticket_id=ticket.ticket_id,
            answer=answer,
            escalated=False,
            metrics=metrics,
            trace=DecisionTrace(
                conversation_id=conv_id,
                handled_by=AGENT_A_ID,
                match_quality=match_quality,
                reused_memory_ids=reused_ids,
                kb_hits=len(kb_hits),
                plan=plan,
                reasoning=reasoning,
            ),
        )

    # 4. Escalate to Tier-2 Specialist Agent (Agent B)
    plan.append("agent_a:escalate_to_agent_b")
    plan.append("agent_b:diagnose_root_cause")

    diag_res = await llm_client.chat_json(
        SPECIALIST_DIAGNOSIS_PROMPT,
        json.dumps({"ticket": ticket.model_dump(), "kb_context": kb_hits}, ensure_ascii=False),
    )
    metrics.input_tokens += diag_res.input_tokens
    metrics.output_tokens += diag_res.output_tokens
    metrics.total_tokens += diag_res.total_tokens
    metrics.llm_calls += 1

    plan.append("agent_b:draft_resolution_and_candidate_learning")
    solve_res = await llm_client.chat_json(
        SPECIALIST_RESOLUTION_PROMPT,
        json.dumps({"ticket": ticket.model_dump(), "diagnosis": diag_res.data}, ensure_ascii=False),
    )
    metrics.input_tokens += solve_res.input_tokens
    metrics.output_tokens += solve_res.output_tokens
    metrics.total_tokens += solve_res.total_tokens
    metrics.llm_calls += 1

    if conv_id:
        await meko_client.track_token_usage(
            conversation_id=conv_id,
            name="tier2_specialist",
            input_tokens=diag_res.input_tokens + solve_res.input_tokens,
            output_tokens=diag_res.output_tokens + solve_res.output_tokens,
            model=settings.llm_model,
        )

    answer = solve_res.data["customer_answer"]
    reasoning = (
        f"Tier-1 miss ({triage_res.data.get('reasoning', 'no match')}). "
        f"Agent B diagnosed: {diag_res.data.get('root_cause')}."
    )

    if conv_id:
        await meko_client.conversation_add_message(
            conversation_id=conv_id,
            agent_id=AGENT_B_ID,
            user_input=f"{ticket.subject}\n{ticket.body}",
            assistant_output=answer,
            reasoning=reasoning,
            plan=plan,
            metadata={"escalated": True, "root_cause": diag_res.data.get("root_cause")},
        )

    # 5. Enqueue Candidate Learning for HITL review (only in shared memory mode)
    candidate_id = None
    if ticket.use_shared_memory:
        plan.append("hitl_gate:enqueue_candidate_learning")
        candidate = hitl_store.add(
            source_ticket_id=ticket.ticket_id,
            source_conversation_id=conv_id,
            source_agent_id=AGENT_B_ID,
            symptom=diag_res.data.get("symptom", ticket.subject),
            root_cause=diag_res.data.get("root_cause", ""),
            verified_fix=solve_res.data.get("verified_fix", ""),
        )
        candidate_id = candidate.id

    metrics.latency_ms = int((time.perf_counter() - started) * 1000)
    return TicketResolution(
        ticket_id=ticket.ticket_id,
        answer=answer,
        escalated=True,
        candidate_learning_id=candidate_id,
        metrics=metrics,
        trace=DecisionTrace(
            conversation_id=conv_id,
            handled_by=AGENT_B_ID,
            match_quality=match_quality,
            reused_memory_ids=[],
            kb_hits=len(kb_hits),
            plan=plan,
            reasoning=reasoning,
        ),
    )