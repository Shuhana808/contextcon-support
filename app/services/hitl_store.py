import uuid
from app.models import ApprovalStatus, CandidateLearning


class HITLStore:
    def __init__(self):
        self._items: dict[str, CandidateLearning] = {}

    def add(
        self,
        source_ticket_id: str,
        source_conversation_id: str | None,
        source_agent_id: str,
        symptom: str,
        root_cause: str,
        verified_fix: str,
    ) -> CandidateLearning:
        item_id = f"learn_{uuid.uuid4().hex[:8]}"
        item = CandidateLearning(
            id=item_id,
            source_ticket_id=source_ticket_id,
            source_conversation_id=source_conversation_id,
            source_agent_id=source_agent_id,
            symptom=symptom,
            root_cause=root_cause,
            verified_fix=verified_fix,
        )
        self._items[item_id] = item
        return item

    def list_by_status(self, status: ApprovalStatus | None = None) -> list[CandidateLearning]:
        if status is None:
            return list(self._items.values())
        return [i for i in self._items.values() if i.status == status]

    def get(self, item_id: str) -> CandidateLearning | None:
        return self._items.get(item_id)


hitl_store = HITLStore()