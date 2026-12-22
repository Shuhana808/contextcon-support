"""Tests for manual human-escalation HITL submission (`/api/hitl/manual`)."""

import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.services.hitl_store import hitl_store


class HitlManualEndpointTests(unittest.TestCase):
    """Verify `POST /api/hitl/manual` and shared human-fix HITL behavior."""

    def setUp(self) -> None:
        hitl_store.clear()

    def tearDown(self) -> None:
        hitl_store.clear()

    def _mock_meko_client(self):
        return patch.multiple(
            "app.api.routes.meko_client",
            connect=AsyncMock(return_value=None),
            close=AsyncMock(return_value=None),
            conversation_create=AsyncMock(return_value="conv_human_123"),
            conversation_add_message=AsyncMock(return_value={"status": "ok"}),
            memory_add=AsyncMock(return_value={"memory_id": "mem_human_456"}),
            memory_promote=AsyncMock(return_value={"promoted": True}),
        )

    def test_manual_submits_directly_to_memory_add_and_promote(self) -> None:
        """Default `POST /api/hitl/manual` commits to `memory_add` and `memory_promote`."""
        with self._mock_meko_client():
            from app.api.routes import meko_client

            with TestClient(app) as client:
                resp = client.post(
                    "/api/hitl/manual",
                    json={
                        "source_ticket_id": "ESC-402",
                        "symptom": "  SEPA payout held for DE IBAN on NL entity  ",
                        "root_cause": "Cross-border IBAN entity mismatch triggers compliance hold",
                        "verified_fix": "Verify entity registration country matches payout IBAN or submit cross-border addendum.",
                        "reviewer": "eng_alice",
                        "notes": "Verified with compliance ops",
                    },
                )

            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["status"], "approved")
            self.assertEqual(body["source_ticket_id"], "ESC-402")
            self.assertEqual(body["source_agent_id"], "human_support_lead")
            self.assertEqual(body["source_conversation_id"], "conv_human_123")
            self.assertEqual(body["meko_memory_id"], "mem_human_456")
            self.assertTrue(body["promoted"])
            self.assertEqual(body["symptom"], "SEPA payout held for DE IBAN on NL entity")

            meko_client.conversation_create.assert_awaited_once()
            meko_client.conversation_add_message.assert_awaited_once()
            meko_client.memory_add.assert_awaited_once()
            add_kwargs = meko_client.memory_add.await_args.kwargs
            self.assertEqual(add_kwargs["agent_id"], "human_support_lead")
            self.assertEqual(add_kwargs["conversation_id"], "conv_human_123")
            self.assertIn("[VERIFIED SUPPORT FIX | Source: ESC-402]", add_kwargs["text"])
            self.assertEqual(add_kwargs["metadata"]["approved_by"], "eng_alice")
            self.assertEqual(add_kwargs["metadata"]["source_agent_id"], "human_support_lead")
            self.assertTrue(add_kwargs["metadata"]["verified"])

            meko_client.memory_promote.assert_awaited_once_with(
                memory_ids=["mem_human_456"],
                agent_id="human_support_lead",
                conversation_id="conv_human_123",
            )

    def test_manual_without_promotion_skips_memory_promote(self) -> None:
        """Setting `promote_to_shared=False` calls `memory_add` without `memory_promote`."""
        with self._mock_meko_client():
            from app.api.routes import meko_client

            with TestClient(app) as client:
                resp = client.post(
                    "/api/hitl/manual",
                    json={
                        "symptom": "Webhook 401 on rotated secret",
                        "root_cause": "Parsed JSON re-serialization breaks raw-body HMAC",
                        "verified_fix": "Verify HMAC signature against raw request bytes.",
                        "promote_to_shared": False,
                    },
                )

            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["status"], "approved")
            self.assertEqual(body["source_ticket_id"], "HUMAN-ESCALATION")
            self.assertEqual(body["meko_memory_id"], "mem_human_456")
            self.assertFalse(body["promoted"])
            meko_client.memory_add.assert_awaited_once()
            meko_client.memory_promote.assert_not_called()

    def test_manual_queue_only_then_approve(self) -> None:
        """Setting `commit_immediately=False` queues pending item until HITL approval."""
        with self._mock_meko_client():
            from app.api.routes import meko_client

            with TestClient(app) as client:
                create_resp = client.post(
                    "/api/hitl/manual",
                    json={
                        "source_ticket_id": "ESC-500",
                        "symptom": "Idempotency 409 on retry",
                        "root_cause": "Timestamp refreshed on each retry mutates payload",
                        "verified_fix": "Reuse the initial serialized body and idempotency key on retries.",
                        "commit_immediately": False,
                    },
                )
                self.assertEqual(create_resp.status_code, 200)
                created = create_resp.json()
                self.assertEqual(created["status"], "pending")
                self.assertFalse(created["promoted"])
                meko_client.memory_add.assert_not_called()
                meko_client.memory_promote.assert_not_called()

                approve_resp = client.post(
                    f"/api/hitl/{created['id']}/approve",
                    json={"reviewer": "lead_bob", "promote_to_shared": True},
                )
                self.assertEqual(approve_resp.status_code, 200)
                approved = approve_resp.json()
                self.assertEqual(approved["status"], "approved")
                self.assertTrue(approved["promoted"])
                meko_client.memory_add.assert_awaited_once()
                meko_client.memory_promote.assert_awaited_once()

    def test_manual_rejects_blank_fields_and_surfaces_meko_errors(self) -> None:
        """Blank strings return 422 and Meko tool failures return 502."""
        with self._mock_meko_client():
            from app.api.routes import meko_client

            with TestClient(app) as client:
                bad_resp = client.post(
                    "/api/hitl/manual",
                    json={
                        "symptom": "   ",
                        "root_cause": "Valid root cause",
                        "verified_fix": "Valid fix",
                    },
                )
                self.assertEqual(bad_resp.status_code, 422)

                meko_client.memory_promote.side_effect = RuntimeError("promote failed")
                err_resp = client.post(
                    "/api/hitl/manual",
                    json={
                        "symptom": "3DS timeout in EU",
                        "root_cause": "Client timeout set below 15s",
                        "verified_fix": "Increase 3DS ACS challenge timeout to 20s.",
                    },
                )
                self.assertEqual(err_resp.status_code, 502)
                self.assertIn("Meko memory_promote failed", err_resp.json()["detail"])

    def test_human_fix_alias_endpoint_remains_compatible(self) -> None:
        """Existing `POST /api/hitl/human-fix` route continues working identically."""
        with self._mock_meko_client():
            with TestClient(app) as client:
                resp = client.post(
                    "/api/hitl/human-fix",
                    json={
                        "source_ticket_id": "HUMAN-ESC-001",
                        "symptom": "Safari 18 Apple Pay session aborted",
                        "root_cause": "Async await before ApplePaySession.begin()",
                        "verified_fix": "Call ApplePaySession.begin() synchronously in click handler.",
                    },
                )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["status"], "approved")
            self.assertTrue(resp.json()["promoted"])


if __name__ == "__main__":
    unittest.main()
