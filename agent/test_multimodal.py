"""Offline Streamlit and media regression tests. No external API calls."""
import sqlite3
import unittest
import wave
from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from PIL import Image
from streamlit.testing.v1 import AppTest

from . import streamlit_page
from .config import ROOT
from .demo_identity import DEFAULT_DEMO_CUSTOMER, DemoIdentity
from .media import extract_receipt, media_key, process_once, transcribe_recording
from .model_router import RouterError
from .support_agent import SupportAgent
from .test_support import StubRouter
from .tickets import TicketStore


class MultimodalTests(unittest.TestCase):
    def test_transcript_is_exact_and_processed_once(self):
        with BytesIO() as output:
            with wave.open(output, "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(b"\x01\x00" * 100)
            wav = output.getvalue()
        router = Mock()
        router.route.return_value = "B001245 ki 7520 PKR receipt."
        cache = {}
        key = media_key("audio", wav)
        for _ in range(2):
            self.assertEqual(process_once(cache, key, lambda: transcribe_recording(router, wav)),
                             ("B001245 ki 7520 PKR receipt.", None))
        router.route.assert_called_once()
        for unsupported in (b"", b"invalid-wav"):
            with self.assertRaises(RouterError):
                transcribe_recording(router, unsupported)

    def test_receipt_fields_preserve_strings_and_missing_values(self):
        for format in ("PNG", "JPEG"):
            with self.subTest(format=format), BytesIO() as output:
                Image.new("RGB", (100, 60), "white").save(output, format=format)
                router = Mock()
                router.route.return_value = '{"booking_id":"B001245","date":null,"amount":"۷۵۲۰ PKR","service":"صفائی"}'
                fields = extract_receipt(router, output.getvalue())
                self.assertEqual(fields, {"booking_id": "B001245", "date": "", "amount": "۷۵۲۰ PKR",
                                          "service": "صفائی", "payment": ""})
        with self.assertRaises(RouterError):
            extract_receipt(Mock(), b"invalid image")

    def test_failures_are_cached_for_identical_uploads(self):
        operation = Mock(side_effect=RouterError("Offline test failure"))
        cache = {}
        for _ in range(2):
            self.assertEqual(process_once(cache, "asset", operation), (None, "Offline test failure"))
        operation.assert_called_once()

    def test_streamlit_reviews_corrected_media_and_reuses_extractions(self):
        with TemporaryDirectory(dir=ROOT, prefix=".assist-media-test-") as temp:
            router = StubRouter(["Transcript received.", "Receipt received."])
            agent = SupportAgent(TicketStore(Path(temp) / "tickets.sqlite3", DemoIdentity(DEFAULT_DEMO_CUSTOMER)), router)
            state = {"agent": agent, "messages": [], "media": {}, "submitted": set(),
                     "audio": {}, "notice": None}
            fields = {"booking_id": "B001244", "date": "", "amount": "7520 PKR", "service": "", "payment": ""}
            with BytesIO() as image_buffer:
                Image.new("RGB", (40, 40), "white").save(image_buffer, "JPEG")
                receipt = image_buffer.getvalue()
            with (patch.object(streamlit_page, "new_session", return_value=state),
                  patch.object(streamlit_page.st, "audio_input", return_value=BytesIO(b"offline WAV")),
                  patch.object(streamlit_page.st, "file_uploader", return_value=BytesIO(receipt)),
                  patch.object(streamlit_page, "transcribe_recording", return_value="Booking B001244") as stt,
                  patch.object(streamlit_page, "extract_receipt", return_value=fields) as ocr):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
                app.radio[0].set_value("Sahulat Assist").run()
                next(button for button in app.button if button.label == "Start synthetic demo").click().run()

                def button(label):
                    return next(item for item in app.button if item.label == label)

                button("Transcribe recording").click().run()
                self.assertEqual(len(router.requests), 0)
                app.text_area[0].set_value("Booking B001245").run()
                button("Send transcript").click().run()
                self.assertIn("Booking B001245", router.requests[-1][-1].parts[0].text)
                self.assertTrue(button("Send transcript").disabled)
                button("Extract receipt fields").click().run()
                self.assertEqual(len(router.requests), 1)
                booking = next(item for item in app.text_input if item.label == "Booking reference")
                booking.set_value("B001245").run()
                button("Send verified receipt").click().run()
                message = router.requests[-1][-1].parts[0].text
                self.assertIn('"booking_id": "B001245"', message)
                self.assertIn('"amount": "7520 PKR"', message)
                app.run()
                self.assertFalse(app.exception)
                self.assertTrue(button("Send verified receipt").disabled)
                stt.assert_called_once()
                ocr.assert_called_once()

    def test_streamlit_reruns_confirmation_rejection_history_and_reset(self):
        sequence = [
            ("prepare_ticket", {"category": "booking", "summary": "No-show demo", "booking_id": "B001245"}),
            "Draft is ready.", ("prepare_ticket", {"category": "refund", "summary": "Discard this draft"}),
            "Second draft is ready.",
        ]
        with TemporaryDirectory(dir=ROOT, prefix=".assist-ui-test-") as temp:
            db = Path(temp) / "tickets.sqlite3"
            agent = SupportAgent(TicketStore(db, DemoIdentity(DEFAULT_DEMO_CUSTOMER)), StubRouter(sequence))
            def make_session(identity):
                return {"agent": agent, "messages": [], "media": {}, "submitted": set(),
                        "audio": {}, "notice": None}
            with patch.object(streamlit_page, "new_session", side_effect=make_session):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
                app.radio[0].set_value("Sahulat Assist").run()
                next(button for button in app.button if button.label == "Start synthetic demo").click().run()
                next(button for button in app.button if button.label == "Enable ticket draft for next typed message").click().run()
                app.chat_input[0].set_value("Please create a ticket for B001245.").run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.chat_message), 2)
                self.assertFalse(db.exists())
                self.assertIsNotNone(agent.draft)
                def button(label):
                    return next(item for item in app.button if item.label == label)

                app.run()
                self.assertEqual(len(app.chat_message), 2)
                with patch.object(streamlit_page, "speak", side_effect=RouterError("Playback unavailable")) as tts:
                    button("Generate audio").click().run()
                    app.run()
                    tts.assert_called_once()
                    self.assertTrue(any("Playback unavailable" in message.value for message in app.warning))
                    self.assertEqual(len(app.chat_message), 2)
                button("Confirm Ticket").click().run()
                self.assertFalse(app.exception)
                self.assertIsNone(agent.draft)
                self.assertIn("Ticket submitted", app.success[0].value)
                app.run()
                with closing(sqlite3.connect(db)) as connection:
                    self.assertEqual(connection.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0], 1)
                self.assertEqual(len(app.dataframe[-1].value), 1)
                self.assertIn("Approved (PKT)", app.dataframe[-1].value.columns)
                button("Enable ticket draft for next typed message").click().run()
                app.chat_input[0].set_value("Please prepare another ticket.").run()
                button("Reject").click().run()
                self.assertIsNone(agent.draft)
                app.selectbox[0].select("Urdu / اردو").run()
                self.assertTrue(any(item.label == "نئی گفتگو" for item in app.button))
                button("نئی گفتگو").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.chat_message), 0)
                self.assertEqual(len(app.dataframe[-1].value), 1)


if __name__ == "__main__":
    unittest.main()
