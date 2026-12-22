"""Pydantic request, response, trace, and HITL schemas for the support API."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field, field_validator


class TicketRequest(BaseModel):
    """Incoming support ticket payload submitted to `/api/tickets/solve`."""

    ticket_id: str
    customer_id: str = "cust_demo"
    subject: str
    body: str
    language: str = "en"
    # Toggle to run Baseline vs Meko Shared Memory through the exact same pipeline
    use_shared_memory: bool = True


class UsageMetrics(BaseModel):
    """Aggregated token, call-count, and latency telemetry for solving one ticket."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    latency_ms: int = 0


class DecisionTrace(BaseModel):
    """Explainability trace recording routing, retrieval quality, and agent plan."""

    conversation_id: str | None = None
    handled_by: str                      # "tier1_triage" | "tier2_specialist"
    match_quality: str | None = None     # Meko band: "high" | "mid" | "low"
    reused_memory_ids: list[str] = Field(default_factory=list)
    kb_hits: int = 0
    plan: list[str] = Field(default_factory=list)
    reasoning: str = ""


class TicketResolution(BaseModel):
    """Final ticket response including customer reply, metrics, and decision trace."""

    ticket_id: str
    answer: str
    escalated: bool
    candidate_learning_id: str | None = None
    metrics: UsageMetrics
    trace: DecisionTrace


class ApprovalStatus(str, Enum):
    """Review lifecycle state for a Tier-2 Candidate Learning."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class CandidateLearning(BaseModel):
    """Structured fix drafted by Tier-2 and queued for human review before promotion."""

    id: str
    source_ticket_id: str
    source_conversation_id: str | None
    source_agent_id: str
    symptom: str
    root_cause: str
    verified_fix: str
    status: ApprovalStatus = ApprovalStatus.PENDING
    meko_memory_id: str | None = None
    promoted: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ApprovalRequest(BaseModel):
    """Human reviewer decision payload for approving a Candidate Learning."""

    reviewer: str = "support_lead"
    edited_fix: str | None = None
    promote_to_shared: bool = True
    notes: str | None = None


class HumanFixRequest(BaseModel):
    """Payload for submitting a human-resolved escalation directly into HITL/Meko."""

    source_ticket_id: str = "HUMAN-ESCALATION"
    symptom: str
    root_cause: str
    verified_fix: str
    reviewer: str = "support_lead"
    promote_to_shared: bool = True
    commit_immediately: bool = True
    notes: str | None = None

    @field_validator("source_ticket_id", "symptom", "root_cause", "verified_fix", "reviewer")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty")
        return cleaned


class DatapackCleanRequest(BaseModel):
    """Options for resetting accumulated memories and conversations in the active datapack."""

    delete_memories: bool = True
    delete_promoted_memories: bool = True
    delete_conversations: bool = True
    clear_hitl: bool = True


class DatapackCleanResponse(BaseModel):
    """Summary of items removed when cleaning the active Meko datapack."""

    datapack_id: str | None = None
    memories_deleted: int = 0
    promoted_memories_deleted: int = 0
    conversations_deleted: int = 0
    hitl_cleared: int = 0
    errors: list[str] = Field(default_factory=list)


class MekoGapItem(BaseModel):
    """Normalized open self-learning gap / to-do surfaced by Meko."""

    id: str | None = None
    action: str = "add_context"
    title: str
    detail: str = ""
    status: str = "open"
    occurrences: int | None = None
    sample_queries: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MekoGapsResponse(BaseModel):
    """Response payload for `GET /api/meko/gaps` wrapping `selflearning_status`."""

    available: bool = True
    datapack_id: str | None = None
    window_days: int | None = None
    open_count: int = 0
    gaps: list[MekoGapItem] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    raw: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None