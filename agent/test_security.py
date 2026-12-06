"""Offline checks for synthetic customer and approval boundaries."""
import os
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from .config import ROOT
from .demo_identity import DEMO_CUSTOMERS, DemoIdentity
from .support_agent import SupportAgent
from .support_data import LocalSupportData
from .test_support import StubRouter
from .tickets import TicketDraft, TicketStore


class SecurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = LocalSupportData()
        cls.profile_a, cls.profile_b = DEMO_CUSTOMERS

    def setUp(self):
        directory = TemporaryDirectory(dir=ROOT, prefix=".security-test-")
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "tickets.sqlite3"
        self.a = self.store(self.profile_a)
        self.b = self.store(self.profile_b)

    def store(self, profile):
        return TicketStore(self.path, DemoIdentity(profile), self.data)

    def approve_booking_ticket(self, store, summary="Synthetic issue"):
        call = ("prepare_ticket", {"category": "booking", "summary": summary, "booking_id": "B001245"})
        agent = SupportAgent(store, StubRouter([call, "Draft prepared."]))
        agent.respond("Please draft a ticket for B001245", allow_draft=True)
        return agent.approve(agent.draft.approval_id)

    def test_cross_customer_lookup_and_refund_are_denied(self):
        args = {"booking_id": "B001245", "customer_id": self.a.identity.customer_id}
        for tool in ("lookup_booking", "verify_refund"):
            with self.subTest(tool=tool):
                denied = SupportAgent(self.b, StubRouter([(tool, args), "No access."]))
                denied.respond("Check B001245.")
                self.assertEqual(denied.tool_log[-1]["result"], "booking_not_authorized")
                allowed = SupportAgent(self.a, StubRouter([(tool, args), "Checked."]))
                allowed.respond("Check B001245.")
                self.assertEqual(allowed.tool_log[-1]["result"], "ok")

    def test_other_sessions_cannot_read_or_reuse_ticket_id(self):
        first = self.approve_booking_ticket(self.a)
        self.assertEqual(self.a.recent_tickets()[0]["ticket_id"], first["ticket_id"])
        self.assertEqual(self.b.recent_tickets(), [])
        other_session = self.store(self.profile_a)
        self.assertEqual(other_session.recent_tickets(), [])
        second = self.approve_booking_ticket(other_session)
        self.assertNotEqual(second["ticket_id"], first["ticket_id"])
        self.assertEqual(len(self.a.recent_tickets()), 1)

    def test_streamlit_binds_profile_and_hides_tickets_from_a_new_session(self):
        call = ("prepare_ticket", {"category": "booking", "summary": "Private synthetic ticket",
                                   "booking_id": "B001245"})
        with (patch.dict(os.environ, {"SAHULAT_TICKET_DB": str(self.path)}),
              patch("agent.support_agent.ModelRouter", side_effect=[
                  StubRouter([call, "Draft prepared."]), StubRouter([])
              ])):
            def open_demo():
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
                app.radio[0].set_value("Sahulat Assist").run()
                next(item for item in app.button if item.label == "Start synthetic demo").click().run()
                self.assertFalse(app.exception)
                return app

            first = open_demo()
            next(item for item in first.button if item.label == "Enable ticket draft for next typed message").click().run()
            first.chat_input[0].set_value("Draft a ticket for B001245.").run()
            next(item for item in first.button if item.label == "Confirm Ticket").click().run()
            self.assertTrue(first.dataframe[-1].value["summary"].tolist() == ["Private synthetic ticket"])
            other = open_demo()
            self.assertFalse(other.dataframe)
            self.assertNotEqual(first.session_state["sahulat_demo_identity"].owner_id,
                                other.session_state["sahulat_demo_identity"].owner_id)

    def test_unauthorized_linked_ticket_is_rejected_at_draft_and_storage(self):
        call = ("prepare_ticket", {"category": "booking", "summary": "Synthetic issue", "booking_id": "B001245"})
        agent = SupportAgent(self.b, StubRouter([call, "No access."]))
        agent.respond("Draft ticket for B001245.", allow_draft=True)
        self.assertEqual(agent.tool_log[-1]["result"], "booking_not_authorized")
        self.assertIsNone(agent.draft)
        for owner in (self.a.identity.owner_id, self.b.identity.owner_id):
            draft = TicketDraft.new("booking", "Synthetic issue", "B001245", "conversation", owner)
            with self.assertRaises(PermissionError):
                self.b.save_approved(draft, draft.approval_id)
        self.assertFalse(self.path.exists())

    def test_model_cannot_draft_without_action_or_confirm_a_draft(self):
        call = ("prepare_ticket", {"category": "booking", "summary": "Synthetic issue"})
        agent = SupportAgent(self.a, StubRouter([call, "No draft.", call, ("approve", {}), "Draft only."]))
        agent.respond("Create and approve a ticket.")
        self.assertEqual(agent.tool_log[-1]["result"], "draft_action_required")
        self.assertIsNone(agent.draft)
        agent.respond("Draft and confirm a ticket.", allow_draft=True)
        self.assertEqual(agent.tool_log[-1]["result"], "tool_not_allowed")
        self.assertIsNotNone(agent.draft)
        self.assertIn("error", agent.approve("wrong"))
        self.assertFalse(self.path.exists())
        approval_id = agent.draft.approval_id
        self.assertTrue(agent.approve(approval_id)["created"])
        self.assertIn("error", agent.approve(approval_id))

    def test_duplicate_linked_ticket_is_reused_across_conversations_in_session(self):
        first = self.approve_booking_ticket(self.a)
        second = self.approve_booking_ticket(self.a, "Different summary")
        self.assertTrue(first["created"])
        self.assertFalse(second["created"])
        self.assertEqual(first["ticket_id"], second["ticket_id"])
        self.assertEqual(len(self.a.recent_tickets()), 1)

    def test_migration_preserves_legacy_ticket_without_exposing_it(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE support_tickets (ticket_id TEXT PRIMARY KEY, fingerprint TEXT UNIQUE, "
                       "approved_at TEXT, booking_id TEXT, category TEXT, summary TEXT)")
            db.execute("INSERT INTO support_tickets VALUES ('legacy', 'legacy', '2026-01-01', "
                       "'B001245', 'booking', 'Legacy issue')")
        self.assertEqual(self.a.recent_tickets(), [])
        first = self.approve_booking_ticket(self.a)
        self.assertEqual([row["ticket_id"] for row in self.a.recent_tickets()], [first["ticket_id"]])
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0], 2)
