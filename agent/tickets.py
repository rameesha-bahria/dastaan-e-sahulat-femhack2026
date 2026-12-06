"""SQLite persistence. Only an approved Python draft can reach the insert."""
import hashlib
import sqlite3
import uuid
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .support_data import LocalSupportData


@dataclass(frozen=True)
class TicketDraft:
    approval_id: str
    category: str
    summary: str
    booking_id: str | None
    conversation_id: str
    owner_id: str

    @classmethod
    def new(cls, category, summary, booking_id, conversation_id, owner_id):
        return cls(uuid.uuid4().hex[:12], category, summary, booking_id, conversation_id, owner_id)


class TicketStore:
    def __init__(self, path, identity, data=None):
        self.path = Path(path)
        self._identity = identity
        self.data = data if data is not None else LocalSupportData()

    @property
    def identity(self):
        return self._identity

    def owns_booking(self, booking_id):
        return self.data.owns_booking(booking_id, self.identity.customer_id)

    def recent_tickets(self):
        if not self.path.exists():
            return []
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            columns = {row[1] for row in db.execute("PRAGMA table_info(support_tickets)")}
            if "owner_id" not in columns:
                return []
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(
                """SELECT ticket_id, approved_at, booking_id, category, summary
                   FROM support_tickets WHERE owner_id = ?
                   ORDER BY approved_at DESC, rowid DESC LIMIT 50""",
                (self.identity.owner_id,),
            )]

    def save_approved(self, draft, approval_id):
        if approval_id != draft.approval_id:
            raise ValueError("The approval ID does not match the current ticket draft.")
        if draft.owner_id != self.identity.owner_id or (
            draft.booking_id and not self.owns_booking(draft.booking_id)
        ):
            raise PermissionError("Ticket is outside the current demo identity.")
        # One ticket per booking and category. For unlinked requests, dedupe within a conversation.
        identity = (draft.booking_id or f"{draft.conversation_id}:{' '.join(draft.summary.casefold().split())}")
        fingerprint = hashlib.sha256(f"{draft.owner_id}:{draft.category}:{identity}".encode()).hexdigest()
        ticket_id = f"SA-{uuid.uuid4().hex.upper()}"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""
                CREATE TABLE IF NOT EXISTS support_tickets (
                    ticket_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL UNIQUE,
                    approved_at TEXT NOT NULL, booking_id TEXT,
                    category TEXT NOT NULL, summary TEXT NOT NULL, owner_id TEXT
                )
            """)
            columns = {row[1] for row in db.execute("PRAGMA table_info(support_tickets)")}
            if "owner_id" not in columns:
                db.execute("ALTER TABLE support_tickets ADD COLUMN owner_id TEXT")
            cursor = db.execute(
                """INSERT INTO support_tickets
                   (ticket_id, fingerprint, approved_at, booking_id, category, summary, owner_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(fingerprint) DO NOTHING""",
                (ticket_id, fingerprint, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 draft.booking_id, draft.category, draft.summary, draft.owner_id),
            )
            saved = db.execute(
                "SELECT ticket_id FROM support_tickets WHERE fingerprint = ? AND owner_id = ?",
                (fingerprint, self.identity.owner_id),
            ).fetchone()
            return {"ticket_id": saved[0], "created": cursor.rowcount == 1}
