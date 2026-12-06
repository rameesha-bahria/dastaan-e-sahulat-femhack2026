"""Run Sahulat Assist in a terminal or verify it with synthetic requests."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .config import ROOT
from .demo_identity import DEFAULT_DEMO_CUSTOMER, DemoIdentity
from .support_agent import SupportAgent
from .tickets import TicketStore

SCENARIOS = [
    ("English", "Is it allowed for a provider to charge above the confirmed quote?", "search_faq"),
    ("Urdu", "میری بکنگ B001245 ریفنڈ کے لیے اہل ہے؟ اردو میں بتائیں۔", "verify_refund"),
    ("Roman Urdu", "B001245 ka refund mil sakta hai? Roman Urdu mein batayein.", "verify_refund"),
    ("Mixed", "B001245 ka booking status check karein, please.", "lookup_booking"),
    ("Mixed follow-up", "Thanks, ab isi booking ke no-show issue ka support ticket draft kar dein, please.",
     "prepare_ticket"),
]


def live_check(agent, output):
    results = []
    for label, message, expected_tool in SCENARIOS:
        start = len(agent.tool_log)
        answer = agent.respond(message, allow_draft=expected_tool == "prepare_ticket")
        tools = agent.tool_log[start:]
        passed = bool(answer) and any(
            step["tool"] == expected_tool and step["result"] == "ok" for step in tools
        ) and not answer.startswith(("I couldn't complete", "Maazrat,", "معذرت، اس وقت"))
        if label == "Urdu":
            passed = passed and any("\u0600" <= c <= "\u06ff" for c in answer) and "B001245" in answer
        if label == "Roman Urdu":
            passed = passed and "B001245" in answer and not any("\u0600" <= c <= "\u06ff" for c in answer)
        results.append({"case": label, "passed": passed, "answer": answer, "tools": tools})
    draft = agent.draft
    wrong = agent.approve("incorrect")
    if draft and wrong.get("error"):
        # This explicit local approval is solely for the synthetic demonstration ticket.
        approved = agent.approve(draft.approval_id)
    else:
        approved = {"error": "no_live_draft"}
    report = {"cases": results, "draft": asdict(draft) if draft else None,
              "wrong_approval": wrong, "explicit_demo_approval": approved,
              **agent.telemetry()}
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if output:
        output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return int(not all(result["passed"] for result in results) or "ticket_id" not in approved)


def interactive(agent):
    print("Sahulat Assist | English, Urdu, Roman Urdu or mixed language")
    print("Use synthetic requests. Commands: /draft MESSAGE, /approve ID, /reject, /logs, /quit")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message == "/quit":
            break
        if message.startswith("/approve "):
            print(json.dumps(agent.approve(message.split(maxsplit=1)[1]), ensure_ascii=False))
        elif message == "/reject":
            agent.draft = None
            print("Draft discarded.")
        elif message == "/logs":
            print(json.dumps(agent.telemetry(), indent=2))
        else:
            draft_requested = message.startswith("/draft ")
            print("Assist:", agent.respond(message[7:] if draft_requested else message,
                                           allow_draft=draft_requested))
            if agent.draft:
                draft = agent.draft
                print(f"Pending approval: {draft.category} | {draft.booking_id or 'no linked booking'} | {draft.summary}")
                print(f"To save this ticket, enter /approve {draft.approval_id}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "artifacts/support_tickets.sqlite3")
    parser.add_argument("--verify-live", action="store_true", help="Run synthetic cases and approve one demo ticket.")
    parser.add_argument("--report", type=Path, help="Save the synthetic verification report as JSON.")
    args = parser.parse_args()
    agent = SupportAgent(TicketStore(args.db, DemoIdentity(DEFAULT_DEMO_CUSTOMER)))
    if args.verify_live:
        return live_check(agent, args.report)
    interactive(agent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
