"""Tests for `GET /api/meko/gaps` and dashboard Knowledge Gaps UI."""

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.services.meko_client import MekoClient


class MekoGapsTests(unittest.TestCase):
    """Verify `selflearning_status` wrapper, `/api/meko/gaps`, and UI integration."""

    def test_meko_client_selflearning_status_creates_and_cleans_temp_conversation(self) -> None:
        """`MekoClient.selflearning_status` opens and deletes a temp conversation when none is provided."""
        client = MekoClient(mcp_url="https://example.invalid/mcp", api_key="k", datapack_id="dp_123")
        client._datapack_resolved = True
        client._resolved_datapack_id = "dp_123"

        calls: list[tuple[str, dict]] = []

        async def fake_call_tool(name: str, args: dict) -> dict:
            calls.append((name, dict(args)))
            if name == "selflearning_status":
                return {"open_todos": []}
            return {"ok": True}

        with (
            patch.object(client, "conversation_create", AsyncMock(return_value="conv_tmp_sl")),
            patch.object(client, "call_tool", side_effect=fake_call_tool),
        ):
            res = asyncio.run(client.selflearning_status(last=7))

        self.assertEqual(res, {"open_todos": []})
        self.assertEqual(
            calls,
            [
                (
                    "selflearning_status",
                    {"datapack_id": "dp_123", "conversation_id": "conv_tmp_sl", "last": 7},
                ),
                (
                    "conversation_delete",
                    {
                        "conversation_id": "conv_tmp_sl",
                        "agent_id": "admin_selflearning",
                        "datapack_id": "dp_123",
                    },
                ),
            ],
        )

    def test_meko_client_selflearning_status_reuses_explicit_conversation_id(self) -> None:
        """When `conversation_id` is passed explicitly, no temporary conversation is created or deleted."""
        client = MekoClient(mcp_url="https://example.invalid/mcp", api_key="k", datapack_id="dp_123")
        client._datapack_resolved = True
        client._resolved_datapack_id = "dp_123"

        with (
            patch.object(client, "conversation_create", AsyncMock()) as mock_create,
            patch.object(client, "call_tool", AsyncMock(return_value={"open_todos": []})) as mock_call,
        ):
            res = asyncio.run(client.selflearning_status(last=7, conversation_id="conv_existing"))

        self.assertEqual(res, {"open_todos": []})
        mock_create.assert_not_called()
        mock_call.assert_awaited_once_with(
            "selflearning_status",
            {"datapack_id": "dp_123", "conversation_id": "conv_existing", "last": 7},
        )

    def test_get_meko_gaps_normalizes_open_todos_and_excludes_closed(self) -> None:
        """`GET /api/meko/gaps` filters closed items and normalizes open knowledge gaps."""
        raw_status = {
            "datapack_id": "dp_123",
            "window_days": 14,
            "total_searches": 42,
            "match_rate": 0.78,
            "open_todos": [
                {
                    "id": "todo_1",
                    "action": "add_context",
                    "title": "Missing docs for `ERR_3DS_TIMEOUT` on EU cards",
                    "reason": "Repeated low-confidence searches on 3DS challenge timeout",
                    "occurrences": 4,
                    "sample_queries": ["EU 3DS challenge timeout", "ERR_3DS_TIMEOUT"],
                    "status": "open",
                },
                {
                    "id": "todo_2",
                    "action": "add_context",
                    "title": "Already resolved gap",
                    "status": "resolved",
                },
            ],
        }

        with (
            patch("app.api.routes.meko_client.connect", AsyncMock(return_value=None)),
            patch("app.api.routes.meko_client.close", AsyncMock(return_value=None)),
            patch(
                "app.api.routes.meko_client.selflearning_status",
                AsyncMock(return_value=raw_status),
            ) as mock_status,
            TestClient(app) as client,
        ):
            resp = client.get("/api/meko/gaps?last=14")

        self.assertEqual(resp.status_code, 200)
        mock_status.assert_awaited_once_with(last=14)
        body = resp.json()
        self.assertTrue(body["available"])
        self.assertEqual(body["datapack_id"], "dp_123")
        self.assertEqual(body["window_days"], 14)
        self.assertEqual(body["open_count"], 1)
        self.assertEqual(len(body["gaps"]), 1)
        gap = body["gaps"][0]
        self.assertEqual(gap["id"], "todo_1")
        self.assertEqual(gap["action"], "add_context")
        self.assertEqual(gap["occurrences"], 4)
        self.assertEqual(gap["sample_queries"], ["EU 3DS challenge timeout", "ERR_3DS_TIMEOUT"])
        self.assertEqual(body["summary"]["total_searches"], 42)
        self.assertEqual(body["summary"]["match_rate"], 0.78)

    def test_get_meko_gaps_parses_live_meko_todos_shape(self) -> None:
        """Real Meko `todos` shape filters `state='done'` and extracts `why`, `searches`, and `examples`."""
        raw_status = {
            "datapack_id": "dp_123",
            "quality": {"pct": 44, "potential_pct": 100, "searches": 331, "high": 145},
            "todos": [
                {
                    "id": "add_content",
                    "group": "setup",
                    "state": "done",
                    "title": "Add your first document or memory",
                    "why": "Already done.",
                    "searches": 0,
                    "examples": [],
                },
                {
                    "id": "add_context",
                    "group": "improve",
                    "state": "todo",
                    "title": "Add context for 186 searches that found little or nothing",
                    "why": "These searches found little or nothing.",
                    "searches": 186,
                    "examples": [
                        {"label": "InvalidAccessError when calling initApplePay", "count": 11},
                        {"label": "SEPA Instant settlement not releasing", "count": 6},
                    ],
                },
            ],
        }

        with (
            patch("app.api.routes.meko_client.connect", AsyncMock(return_value=None)),
            patch("app.api.routes.meko_client.close", AsyncMock(return_value=None)),
            patch(
                "app.api.routes.meko_client.selflearning_status",
                AsyncMock(return_value=raw_status),
            ),
            TestClient(app) as client,
        ):
            resp = client.get("/api/meko/gaps")

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["open_count"], 1)
        gap = body["gaps"][0]
        self.assertEqual(gap["id"], "add_context")
        self.assertEqual(gap["action"], "add_context")
        self.assertEqual(gap["status"], "todo")
        self.assertEqual(gap["detail"], "These searches found little or nothing.")
        self.assertEqual(gap["occurrences"], 186)
        self.assertEqual(
            gap["sample_queries"],
            [
                "InvalidAccessError when calling initApplePay (11x)",
                "SEPA Instant settlement not releasing (6x)",
            ],
        )

    def test_get_meko_gaps_handles_disabled_tool_and_unexpected_errors(self) -> None:
        """Disabled `selflearning_status` degrades gracefully; other errors return 502."""
        with (
            patch("app.api.routes.meko_client.connect", AsyncMock(return_value=None)),
            patch("app.api.routes.meko_client.close", AsyncMock(return_value=None)),
            patch(
                "app.api.routes.meko_client.selflearning_status",
                AsyncMock(side_effect=RuntimeError("Tool 'selflearning_status' not found")),
            ),
            TestClient(app) as client,
        ):
            resp = client.get("/api/meko/gaps")

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["available"])
        self.assertEqual(body["open_count"], 0)
        self.assertIn("not found", body["error"])

        with (
            patch("app.api.routes.meko_client.connect", AsyncMock(return_value=None)),
            patch("app.api.routes.meko_client.close", AsyncMock(return_value=None)),
            patch(
                "app.api.routes.meko_client.selflearning_status",
                AsyncMock(side_effect=RuntimeError("upstream gateway timeout")),
            ),
            TestClient(app) as client,
        ):
            err_resp = client.get("/api/meko/gaps")

        self.assertEqual(err_resp.status_code, 502)
        self.assertIn("Meko selflearning_status failed", err_resp.json()["detail"])

    def test_dashboard_includes_knowledge_gaps_ui(self) -> None:
        """Dashboard HTML exposes Knowledge Gaps subtab, benchmark panel, and API fetch."""
        with (
            patch("app.api.routes.meko_client.connect", AsyncMock(return_value=None)),
            patch("app.api.routes.meko_client.close", AsyncMock(return_value=None)),
            TestClient(app) as client,
        ):
            resp = client.get("/")

        self.assertEqual(resp.status_code, 200)
        html = resp.text
        self.assertIn('data-subtab="gaps"', html)
        self.assertIn('id="meko-gaps-list"', html)
        self.assertIn('id="bench-gaps-panel"', html)
        self.assertIn('"/api/meko/gaps"', html)
        self.assertIn("data-fill-gap-idx", html)


if __name__ == "__main__":
    unittest.main()
