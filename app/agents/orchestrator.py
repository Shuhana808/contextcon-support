"""Two-tier support ticket orchestration across Agent A (triage) and Agent B (specialist)."""

import json
import time
import uuid
from typing import Any

from app.config import settings
from app.models import DecisionTrace, TicketRequest, TicketResolution, UsageMetrics
from app.services.hitl_store import hitl_store
from app.services.llm_client import llm_client
from app.services.meko_client import meko_client

AGENT_A_ID = "tier1_triage_agent"
AGENT_B_ID = "tier2_specialist_agent"

TRIAGE_SYSTEM_PROMPT = """You are Tier-1 Support Triage Agent (Agent A).
Review the incoming ticket and the compact Meko context (`verified_memories` and `static_kb`).

Decision rules:
1. `verified_memories` (from prior Tier-2 or human resolutions): Resolve on Tier-1 (`can_resolve: true`) if a verified memory matches the same underlying root cause/mechanism—even if phrased differently, in another language, or involving a different EEA country/IBAN/SDK runtime. Adapt the verified fix to the customer's language and details, and include its `id` in `reused_memory_ids`.
2. `static_kb` (general product overview): Do NOT resolve on Tier-1 using `static_kb` alone if the ticket asks about an unexplained bug/regression (e.g., unexpected 409/401/timeouts/Safari errors/stuck payouts) OR requests manual fulfillment, account changes, or compliance documents (e.g., VAT invoice reissue, PCI-DSS AoC / SOC 2 documents, rate limit increases, IP allowlists, new currency accounts, bulk exports). In those cases, set `can_resolve: false` so it escalates.
3. Never guess or reuse unrelated fixes. Reply in the customer's language when resolving.

Return strict JSON:
{
  "can_resolve": boolean,
  "confidence": float (0.0 to 1.0),
  "reused_memory_ids": ["exact id of any matched verified_memory entry"],
  "reasoning": "brief explanation of why you resolved or escalated",
  "answer": "customer-facing reply if can_resolve is true, else empty string"
}"""

SPECIALIST_DIAGNOSIS_PROMPT = """You are Tier-2 Support Specialist Agent (Agent B).
Tier-1 could not resolve this ticket from existing memory.
Analyze the ticket deeply, identify the concrete technical root cause, and draft a remediation plan.
If the issue reflects a generalizable product/integration pattern (e.g., cross-border entity vs. IBAN country hold, async gesture timing, raw-body HMAC verification, per-retry timestamp mutating idempotency payload), state the pattern in general terms so future similar tickets match cleanly.

Return strict JSON:
{
  "symptom": "concise normalized symptom signature (include key error codes/platforms)",
  "root_cause": "concrete, generalizable technical root cause",
  "diagnostic_steps": ["step 1", "step 2", "step 3"]
}"""

SPECIALIST_RESOLUTION_PROMPT = """You are Tier-2 Support Specialist Agent (Agent B).
Using the diagnosis below, write:
1. A clear customer-facing resolution in the customer's language.
2. A concise, reusable runbook fix (in English) written as a generalizable rule applicable across affected countries, runtimes, or paraphrases, with exact steps/versions/workarounds.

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


def _compact_context(
    memories: list[dict[str, Any]],
    kb_hits: list[dict[str, Any]],
    *,
    max_memories: int = 4,
    max_kb: int = 3,
    max_chars: int = 700,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Strip bloated Meko metadata and deduplicate promoted memories across sources."""
    compact_memories: list[dict[str, Any]] = []
    compact_kb: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()

    def _add_hits(raw_items: list[dict[str, Any]], *, allow_kb: bool) -> None:
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            meta_filters = item.get("metadata_filters") or {}
            item_meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            hit_id = str(
                meta_filters.get("memory_id")
                or item.get("memory_id")
                or item.get("id")
                or ""
            ).strip()
            raw_text = str(
                item.get("chunk_text")
                or item.get("memory")
                or item.get("content")
                or item.get("text")
                or item.get("chunk")
                or ""
            ).strip()
            if not raw_text:
                continue

            is_memory = (
                meta_filters.get("source") == "memory"
                or item_meta.get("verified") is True
                or raw_text.startswith("[VERIFIED SUPPORT FIX")
            )
            # Ignore unverified auto-extracted conversation summaries from the memory stream
            # so they neither masquerade as verified fixes nor pollute static_kb.
            if not is_memory and not allow_kb:
                continue

            norm_key = " ".join(raw_text.lower().split())[:180]
            if (hit_id and hit_id in seen_ids) or norm_key in seen_texts:
                continue
            if hit_id:
                seen_ids.add(hit_id)
            seen_texts.add(norm_key)

            entry: dict[str, Any] = {
                "id": hit_id,
                "text": raw_text[:max_chars] + ("..." if len(raw_text) > max_chars else ""),
            }
            score = next(
                (
                    item.get(k)
                    for k in ("score", "similarity", "rerank_score")
                    if item.get(k) is not None
                ),
                None,
            )
            if isinstance(score, (int, float)):
                entry["score"] = round(float(score), 3)

            if is_memory:
                if len(compact_memories) < max_memories:
                    compact_memories.append(entry)
            elif len(compact_kb) < max_kb:
                compact_kb.append(entry)

    # Process KB hits first so promoted verified fixes are never crowded out.
    _add_hits(kb_hits, allow_kb=True)
    _add_hits(memories, allow_kb=False)
    return compact_memories, compact_kb


def _compact_ticket(ticket: TicketRequest) -> dict[str, str]:
    """Return only the ticket fields needed by LLM prompts."""
    return {
        "ticket_id": ticket.ticket_id,
        "language": ticket.language,
        "subject": ticket.subject,
        "body": ticket.body,
    }


async def solve_ticket(ticket: TicketRequest) -> TicketResolution:
    """Resolve a support ticket via Tier-1 retrieval or escalate to Tier-2 and HITL."""
    started = time.perf_counter()
    metrics = UsageMetrics()
    plan: list[str] = []

    # 1. Open a fresh Meko conversation container for trace attribution
    conv_id = await meko_client.conversation_create(
        agent_id=AGENT_A_ID,
        session_id=f"{ticket.ticket_id}_{uuid.uuid4().hex[:8]}",
        title=f"[{ticket.ticket_id}] {ticket.subject}",
        metadata={
            "ticket_id": ticket.ticket_id,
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
    compact_memories, compact_kb = _compact_context(memories, kb_hits)
    compact_ticket = _compact_ticket(ticket)

    # 3. Tier-1 Triage decision
    triage_prompt = json.dumps(
        {
            "ticket": compact_ticket,
            "meko_match_quality": match_quality,
            "verified_memories": compact_memories,
            "static_kb": compact_kb,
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
                kb_hits=len(compact_kb),
                plan=plan,
                reasoning=reasoning,
            ),
        )

    # 4. Escalate to Tier-2 Specialist Agent (Agent B)
    plan.append("agent_a:escalate_to_agent_b")
    plan.append("agent_b:diagnose_root_cause")

    diag_res = await llm_client.chat_json(
        SPECIALIST_DIAGNOSIS_PROMPT,
        json.dumps({"ticket": compact_ticket, "kb_context": compact_kb}, ensure_ascii=False),
    )
    metrics.input_tokens += diag_res.input_tokens
    metrics.output_tokens += diag_res.output_tokens
    metrics.total_tokens += diag_res.total_tokens
    metrics.llm_calls += 1

    plan.append("agent_b:draft_resolution_and_candidate_learning")
    solve_res = await llm_client.chat_json(
        SPECIALIST_RESOLUTION_PROMPT,
        json.dumps({"ticket": compact_ticket, "diagnosis": diag_res.data}, ensure_ascii=False),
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
            kb_hits=len(compact_kb),
            plan=plan,
            reasoning=reasoning,
        ),
    )