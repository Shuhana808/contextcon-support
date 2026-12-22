"""Tests verifying Clean Datapack behavior and workspace UI structure."""

import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.services.hitl_store import hitl_store
from app.services.meko_client import MekoClient


class CleanDatapackAndUiTests(unittest.TestCase):
    """Verify `clean_datapack` deletes promoted & unpromoted memories while preserving static KB."""

    def setUp(self) -> None:
        hitl_store.clear()

    def tearDown(self) -> None:
        hitl_store.clear()

    def test_clean_datapack_deletes_regular_promoted_and_conversations_without_kb_delete(self) -> None:
        """`clean_datapack` fetches `promoted=False` and `promoted=True` and never touches KB docs."""
        client = MekoClient(mcp_url="https://example.invalid/mcp", api_key="k", datapack_id="dp_123")
        client._datapack_resolved = True
        client._resolved_datapack_id = "dp_123"

        calls: list[tuple[str, dict]] = []

        async def fake_call_tool(name: str, args: dict) -> dict:
            calls.append((name, dict(args)))
            if name == "memory_get_all":
                if args.get("promoted"):
                    return {"promoted_memories": [{"id": "mem_prom_1", "agent_id": "tier2_specialist_agent"}]}
                return {"memories": [{"id": "mem_reg_1", "agent_id": "tier2_specialist_agent"}]}
            if name == "conversation_list":
                return {
                    "conversations": [
                        {"id": "conv_ticket_1", "agent_id": "tier1_triage_agent"},
                        {"id": "conv_admin", "agent_id": "admin_cleanup"},
                    ]
                }
            return {"ok": True}

        with (
            patch.object(client, "conversation_create", AsyncMock(return_value="conv_admin")),
            patch.object(client, "call_tool", side_effect=fake_call_tool),
        ):
            import asyncio

            result = asyncio.run(client.clean_datapack())

        self.assertEqual(result["datapack_id"], "dp_123")
        self.assertEqual(result["memories_deleted"], 1)
        self.assertEqual(result["promoted_memories_deleted"], 1)
        self.assertEqual(result["conversations_deleted"], 1)
        self.assertEqual(result["errors"], [])

        tool_names = [name for name, _ in calls]
        self.assertNotIn("memory_delete_all", tool_names)
        self.assertFalse(any("kb" in name or "knowledge" in name or "document" in name for name in tool_names))

        deleted_mem_ids = [args["memory_id"] for name, args in calls if name == "memory_delete_by_id"]
        self.assertEqual(deleted_mem_ids, ["mem_reg_1", "mem_prom_1"])

        deleted_conv_ids = [args["conversation_id"] for name, args in calls if name == "conversation_delete"]
        self.assertEqual(deleted_conv_ids, ["conv_ticket_1", "conv_admin"])

    def test_clean_datapack_route_clears_hitl_and_returns_counts(self) -> None:
        """`POST /api/datapack/clean` delegates to `meko_client.clean_datapack` and clears HITL store."""
        hitl_store.add("T-1", "c-1", "tier2_specialist_agent", "sym", "rc", "fix")
        with (
            patch("app.api.routes.meko_client.connect", AsyncMock(return_value=None)),
            patch("app.api.routes.meko_client.close", AsyncMock(return_value=None)),
            patch(
                "app.api.routes.meko_client.clean_datapack",
                AsyncMock(
                    return_value={
                        "datapack_id": "dp_123",
                        "memories_deleted": 2,
                        "promoted_memories_deleted": 1,
                        "conversations_deleted": 3,
                        "errors": [],
                    }
                ),
            ),
            TestClient(app) as client,
        ):
            resp = client.post("/api/datapack/clean")

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["memories_deleted"], 2)
        self.assertEqual(body["promoted_memories_deleted"], 1)
        self.assertEqual(body["conversations_deleted"], 3)
        self.assertEqual(body["hitl_cleared"], 1)
        self.assertEqual(hitl_store.list_by_status(None), [])

    def test_dashboard_html_layout_and_confirmation_modal(self) -> None:
        """Dashboard includes compact CTA, clean confirmation modal, and right-column live resolution."""
        with (
            patch("app.api.routes.meko_client.connect", AsyncMock(return_value=None)),
            patch("app.api.routes.meko_client.close", AsyncMock(return_value=None)),
            TestClient(app) as client,
        ):
            resp = client.get("/")

        self.assertEqual(resp.status_code, 200)
        html = resp.text
        self.assertIn('id="ticket-body" rows="2"', html)
        self.assertIn('id="clean-confirm-modal"', html)
        self.assertIn("payments_platform_kb.md", html)
        self.assertIn("position: sticky;", html)
        self.assertIn("top: 1.5rem;", html)
        self.assertIn("align-self: start;", html)
        self.assertIn("formatInlineCode", html)
        self.assertIn("call${calls === 1 ? \"\" : \"s\"}", html)

        # Live resolution card renders inside `.workspace-right` after HITL Gate
        right_idx = html.index('class="workspace-right"')
        hitl_idx = html.index('aria-label="HITL Gate"')
        result_idx = html.index('id="runner-result"')
        self.assertLess(right_idx, hitl_idx)
        self.assertLess(hitl_idx, result_idx)


if __name__ == "__main__":
    unittest.main()
