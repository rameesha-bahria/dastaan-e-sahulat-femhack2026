"""Offline regression tests for the support workflow."""
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from google.genai import types

from .config import ROOT
from .demo_identity import DEFAULT_DEMO_CUSTOMER, DemoIdentity
from .model_router import RouterError
from .support_agent import SupportAgent
from .support_data import LocalSupportData
from .tickets import TicketStore


class StubRouter:
    usage = []

    def __init__(self, exchanges):
        self.exchanges = iter(exchanges)
        self.requests = []

    def support_turn(self, contents, instruction, declarations):
        self.requests.append(list(contents))
        value = next(self.exchanges)
        if isinstance(value, Exception):
            raise value
        part = (types.Part.from_text(text=value) if isinstance(value, str) else
                types.Part(function_call=types.FunctionCall(name=value[0], args=value[1])))
        return types.Content(role="model", parts=[part])


class SupportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = LocalSupportData()

    def setUp(self):
        self.temp = TemporaryDirectory(dir=ROOT, prefix=".support-test-")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "tickets.sqlite3"
        self.store = TicketStore(self.path, DemoIdentity(DEFAULT_DEMO_CUSTOMER), self.data)

    def test_policy_retrieval_and_missing_policy(self):
        for query in ("refund", "رقم واپس", "paise wapas", "payment fail ho gayi"):
            with self.subTest(query=query):
                sections = self.data.search_faq(query)["sections"]
                expected = "Payments" if "payment" in query else "Refunds"
                self.assertEqual(sections[0]["section"], expected)
                self.assertLessEqual(len(sections), 2)
        self.assertEqual(LocalSupportData(Path(self.temp.name)).search_faq("refund")["error"],
                         "policy_unavailable")

    def test_booking_and_authoritative_refund(self):
        self.assertEqual(self.data.lookup_booking("B001245")["status"], "No-show")
        self.assertEqual(self.data.verify_refund("B001245")["refund_eligible"], "Yes")
        self.assertEqual(self.data.verify_refund("B000042")["refund_eligible"], "No")
        self.assertEqual(self.data.verify_refund("B000001")["refund_eligible"], "Unknown")
        self.assertEqual(self.data.lookup_booking("bad")["error"], "invalid_booking_id")
        self.assertEqual(self.data.lookup_booking("B999999")["error"], "booking_not_found")

    def test_draft_needs_approval_and_duplicates_reuse_id(self):
        exchanges = [("prepare_ticket", {"category": "booking", "summary": "No-show with demo@example.test",
                                         "booking_id": "B001245"}), "Draft prepared."]
        agent = SupportAgent(self.store, StubRouter(exchanges * 2))
        self.assertEqual(agent.respond("Create a ticket for B001245", allow_draft=True), "Draft prepared.")
        self.assertIn("[redacted]", agent.draft.summary)
        self.assertFalse(self.path.exists())
        self.assertIn("error", agent.approve("wrong"))
        self.assertFalse(self.path.exists())
        first = agent.approve(agent.draft.approval_id)
        self.assertTrue(first["created"])
        self.assertIn("error", agent.approve("wrong"))
        agent.respond("Create that same ticket for B001245.", allow_draft=True)
        duplicate = agent.approve(agent.draft.approval_id)
        self.assertFalse(duplicate["created"])
        self.assertEqual(duplicate["ticket_id"], first["ticket_id"])
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0], 1)

    def test_untrusted_ids_and_unknown_tools(self):
        router = StubRouter([("lookup_booking", {"booking_id": "B001245"}), "Please provide a valid ID.",
                             ("create_ticket", {}), "Approval is required."])
        agent = SupportAgent(self.store, router)
        agent.respond("My booking is B012.")
        self.assertEqual(agent.tool_log[-1]["result"], "invalid_or_unsupplied_booking_id")
        agent.respond("Run the private tool.")
        self.assertEqual(agent.tool_log[-1]["result"], "tool_not_allowed")
        self.assertFalse(self.path.exists())

    def test_history_pii_and_provider_failure(self):
        router = StubRouter(["OK"] * 5 + [RouterError("test timeout")])
        agent = SupportAgent(self.store, router)
        for _ in range(5):
            agent.respond("Please help. My email is demo@example.test.")
        self.assertEqual(len(agent.history), 6)
        self.assertNotIn("demo@example.test", str(router.requests))
        self.assertIn("Maazrat", agent.respond("Mujhe madad chahiye."))

    def test_tool_loop_stops(self):
        agent = SupportAgent(self.store, StubRouter([("search_faq", {"query": "refund"})] * 4))
        self.assertIn("limit", agent.respond("Tell me the refund policy."))
        self.assertEqual(len(agent.tool_log), 4)
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
