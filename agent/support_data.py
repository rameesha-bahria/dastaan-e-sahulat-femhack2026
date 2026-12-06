"""Read-only TF-IDF retrieval and booking tools for the synthetic data pack."""
import csv
import re
from pathlib import Path

from openpyxl import load_workbook
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import ROOT

DATA = ROOT / "data/Sahulat_Data_Pack/clean"
BOOKING_ID = re.compile(r"B[0-9]{6}", re.IGNORECASE | re.ASCII)
FAQ = "sahulat_policies_faq.md"
LOOKUP = "bookings_lookup.xlsx"
SUPPORT_FILES = (FAQ, LOOKUP, "bookings.csv", "services.csv")
ALIASES = {
    "refund": ["رقم واپس", "واپسی", "ریفنڈ", "paise wapas", "paisa wapas"],
    "cancellation rescheduling": ["منسوخ", "ملتوی", "وقت تبدیل", "cancel kar", "reschedule"],
    "pricing quote": ["قیمت", "کرایہ", "زیادہ چارج", "qeemat", "kitne paise"],
    "payment reversal": ["ادائیگی", "کٹ گئے", "payment fail", "paise kat"],
    "safety verified provider": ["حفاظت", "تصدیق", "خاتون", "mehfooz", "khatoon"],
    "support hours escalation": ["معاونت", "شکایت", "مدد", "shikayat", "madad"],
}


class LocalSupportData:
    def __init__(self, directory=DATA):
        self.directory = Path(directory)
        self.sections = []
        self.index = None
        try:
            content = (self.directory / FAQ).read_text(encoding="utf-8")
            self.sections = [(heading.strip(), body.strip()) for heading, body in re.findall(
                r"(?ms)^## (.+?)\n(.*?)(?=^## |\Z)", content) if body.strip()]
            if self.sections:
                self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
                self.index = self.vectorizer.fit_transform(f"{h} {h} {b}" for h, b in self.sections)
        except (OSError, ValueError):
            pass

        self.bookings = self._csv("bookings.csv", "booking_id")
        self.services = self._csv("services.csv", "service_id")
        self.refunds = self._refund_data()

    def _csv(self, name, key):
        try:
            with (self.directory / name).open(encoding="utf-8-sig", newline="") as handle:
                return {row[key]: row for row in csv.DictReader(handle)}
        except (OSError, ValueError, KeyError, csv.Error):
            return None

    def _refund_data(self):
        try:
            workbook = load_workbook(self.directory / LOOKUP, read_only=True, data_only=True)
            try:
                rows = workbook.active.values
                header = tuple(next(rows))
                id_index = header.index("booking_id")
                refund_index = header.index("refund_eligible")
                return {row[id_index]: row[refund_index] for row in rows}
            finally:
                workbook.close()
        except (OSError, ValueError, StopIteration):
            return None

    def search_faq(self, query):
        if self.index is None:
            return {"error": "policy_unavailable"}
        normalized = query[:420].casefold()
        aliases = [english for english, phrases in ALIASES.items() if any(p in normalized for p in phrases)]
        vector = self.vectorizer.transform([" ".join([normalized, *aliases])])
        scores = (self.index @ vector.T).toarray().ravel()
        sections = [
            {"source": FAQ, "section": self.sections[i][0], "text": self.sections[i][1]}
            for i in scores.argsort()[::-1][:2] if scores[i] >= 0.10
        ]
        return {"sections": sections} if sections else {"error": "no_relevant_policy_found"}

    def owns_booking(self, booking_id, customer_id):
        row = (self.bookings or {}).get(booking_id.upper())
        return bool(customer_id and row and row.get("customer_id") == customer_id)

    def lookup_booking(self, booking_id):
        if not BOOKING_ID.fullmatch(booking_id):
            return {"error": "invalid_booking_id"}
        if self.bookings is None:
            return {"error": "bookings_unavailable"}
        if not (row := self.bookings.get(booking_id.upper())):
            return {"error": "booking_not_found", "booking_id": booking_id.upper()}
        service = (self.services or {}).get(row["service_id"], {})
        return {"booking_id": row["booking_id"], "status": row["status"],
                "scheduled_for": row["scheduled_for"], "quoted_price_pkr": row["quoted_price_pkr"],
                "service": service.get("service_name"), "source": "bookings.csv"}

    def verify_refund(self, booking_id):
        booking = self.lookup_booking(booking_id)
        if "error" in booking:
            return booking
        if self.refunds is None:
            return {"error": "refund_lookup_unavailable", "booking_id": booking["booking_id"]}
        eligibility = self.refunds.get(booking["booking_id"])
        if eligibility not in ("Yes", "No"):
            return {"refund_eligible": "Unknown", "booking_id": booking["booking_id"],
                    "source": LOOKUP, "note": "No authoritative eligibility value for this booking."}
        return {"refund_eligible": eligibility, "booking_id": booking["booking_id"], "source": LOOKUP}
