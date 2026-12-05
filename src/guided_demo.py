"""A guided, day-by-day simulation for the Streamlit demo.

The public page should not dump a finished run on the screen. This module keeps one
event alive across reruns and advances it in steps:

    brief -> discovery -> outreach -> waiting days -> offers -> approval -> booked

The catering side uses the real waiting workflow (`Mailbox`, `Clock`, `tick`) and the real
per-vendor graph. Replies are scheduled for future simulated days, only due replies wake a
thread, and follow-ups are written by the agent after a vendor asks for more detail. The
sponsorship side follows the same day clock, with the real classifier and ledger rules.

Everything is simulated. No message, order, agreement or payment leaves this process.
"""
from __future__ import annotations

import shutil
import tempfile
import threading
from collections import defaultdict
from pathlib import Path

from src.agreements import build_agreement, write_agreement
from src.booking import book_catering
from src.cafes import load_cafes
from src.classifier import classify_reply
from src.discovery import rank_cafes
from src.event_spec import track_budget
from src.graph import build_graph
from src.ledger import Ledger
from src.mailbox import Mailbox
from src.clock import Clock
from src.offline_client import offline_client
from src.persistence import open_checkpointer
from src.personas import personas_for
from src.rules import ELIGIBLE, shortlist
from src.runner import (
    pending_payload,
    start_waiting,
    thread_config,
    tick,
    waiting_payload,
)

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "spec" / "event.json"
CAFE_DATA = ROOT / "data" / "cafes.json"

VENDOR_IDS = ["cat_01", "cat_02", "cat_03"]
VENDOR_NAMES = {persona.vendor_id: persona.name for persona in personas_for("catering")}

TERMINAL_VENDOR_STATUSES = {
    "quoted",
    "approved_exception",
    "needs_approval",
    "needs_review",
    "dropped",
}


class Transcript:
    """Every simulated message, with the day it becomes visible on the page."""

    def __init__(self):
        self.events = []
        self._sequence = 0
        self._lock = threading.Lock()

    def add(self, thread_id, track, role, kind, body, *, day, name="", note=""):
        with self._lock:
            self._sequence += 1
            self.events.append(
                {
                    "seq": self._sequence,
                    "thread_id": thread_id,
                    "track": track,
                    "role": role,
                    "kind": kind,
                    "body": body,
                    "day": int(day),
                    "name": name,
                    "note": note,
                }
            )

    def for_thread(self, thread_id, *, up_to_day=None):
        return [
            event
            for event in self.events
            if event["thread_id"] == thread_id
            and (up_to_day is None or event["day"] <= up_to_day)
        ]


def catering_prices(event):
    """Quotes scaled to the entered catering budget, so every intake can complete."""
    cap = track_budget(event, "catering")
    people = max(1, int(event["people"]))
    base = max(1, cap // people)
    return {
        "cat_01": min(260, max(1, round(base * 0.95))),
        "cat_02": min(240, max(1, round(base * 0.87))),
        "cat_03": min(290, max(1, round(base * 0.98))),
    }


class ReplySchedule:
    """A short, readable reply schedule shared by the graph and the transcript."""

    # Day 0 is deliberately silent: every thread is parked in the mailbox, so the page
    # opens on outreach and the first replies only appear when the operator advances a day.
    PLANS = {
        "cat_01": [1],
        "cat_02": [2, 1],
        "cat_03": [1, 1],
    }

    def __init__(self):
        self.calls = defaultdict(int)

    def at_turn(self, vendor_id, turn):
        plan = self.PLANS.get(vendor_id, [0])
        return plan[min(max(0, turn - 1), len(plan) - 1)]

    def delay_for(self, vendor_id):
        self.calls[vendor_id] += 1
        return self.at_turn(vendor_id, self.calls[vendor_id])


class DemoVendors:
    """A multi-turn scripted vendor service that still feeds the real graph.

    The last sentence always contains a parseable quote. Earlier turns deliberately ask
    for details so the classifier routes them to `ask_followup` and the waiting loop has
    something real to show.
    """

    def __init__(self, demo):
        self.demo = demo
        self.prices = catering_prices(demo.event)
        self.advances = {"cat_01": 20, "cat_02": 25, "cat_03": 30}

    def send(self, vendor_id, kind, body):
        self.demo.transcript.add(
            vendor_id,
            "catering",
            "agent",
            kind,
            body,
            day=self.demo.clock.now(),
            name=VENDOR_NAMES.get(vendor_id, vendor_id),
        )

    def reply(self, vendor_id, conversation):
        turns = sum(1 for message in conversation if message.get("role") == "agent")
        due = self.demo.clock.now() + self.demo.schedule.at_turn(vendor_id, turns)
        text = self.text_for(vendor_id, turns)
        self.demo.next_due[vendor_id] = due
        self.demo.transcript.add(
            vendor_id,
            "catering",
            "vendor",
            "reply",
            text,
            day=due,
            name=VENDOR_NAMES.get(vendor_id, vendor_id),
        )
        return text

    def text_for(self, vendor_id, turn):
        price = self.prices[vendor_id]
        advance = self.advances[vendor_id]
        event = self.demo.event
        people = event["people"]
        if vendor_id == "cat_01":
            if turn == 1:
                return (
                    f"Hi! Thanks for thinking of us. For {people} guests we can do a fully "
                    "vegetarian buffet with two starters, three mains, rice, dal, dessert and "
                    f"service staff. Our rate is Rs {price} per head, and we would ask for "
                    f"{advance}% advance to block the date. I can send the full menu if that works."
                )
            return (
                "Confirmed. I have held the date and put the veg menu together. "
                f"The rate remains Rs {price} per head with {advance}% advance, and I will "
                "send the service timeline tomorrow."
            )
        if vendor_id == "cat_02":
            if turn == 1:
                return (
                    "Thank you for reaching out. I am checking the calendar for that date - "
                    "could you confirm the final guest count and whether the venue has a "
                    "service kitchen? I will send the rates as soon as I have those answers."
                )
            return (
                f"Thanks for confirming. For {people} guests we can do the veg buffet with two "
                "starters, three mains, rice, dal, dessert and service staff. The rate is "
                f"Rs {price} per head and we would need {advance}% advance to block the date. "
                "We can adjust the menu for allergies."
            )
        if turn == 1:
            return (
                "Thanks for the note. We can definitely cater this. Could you confirm the "
                "serving style and whether the menu is fully vegetarian? Once I have that I "
                "can put together a proper rate and a sample menu."
            )
        return (
            "Perfect, that helps. For a veg buffet with two starters, three mains, rice, dal, "
            f"dessert and service staff we would be at Rs {price} per head. We ask for "
            f"{advance}% advance to hold the date, and I can share the menu tonight."
        )


def outreach_drafter(event, profile):
    venue = event.get("constraints", {}).get("venue", "the venue")
    return {
        "subject": f"Catering enquiry - {event['name']}",
        "body": (
            f"Hi {profile.name}, we are organising {event['name']} on {event['date']} for "
            f"{event['people']} guests at {venue}, and the menu needs to be fully vegetarian. "
            "Could you share a per-head quote for a veg buffet, what is included, and your "
            "advance terms? I am happy to send the full brief."
        ),
    }


def contact_drafter(event, vendor_id, kind, round_no):
    """The agent's follow-up, written for the specific gap the vendor left."""
    venue = event.get("constraints", {}).get("venue", "the venue")
    people = event["people"]
    if kind == "followup" and vendor_id == "cat_02":
        return (
            f"Final count is {people} guests. {venue} has a prep area and running water, and "
            "we will need service staff for a fully vegetarian buffet. Could you send your "
            "per-head rate and advance terms?"
        )
    if kind == "followup":
        return (
            "Of course - it is a fully vegetarian buffet served at "
            f"{venue} for {people} guests, with service staff. A simple menu is perfect; "
            "please include your per-head rate and advance terms."
        )
    return (
        f"Checking in again on the {event['name']} catering enquiry. Is there anything else "
        "you need from us to put a quote together?"
    )


class GuidedDemo:
    """One simulated event, advanced one day at a time."""

    def __init__(self, event, *, live=False):
        self.event = event
        self.live = live
        self.client = None if live else offline_client()
        self.dir = Path(tempfile.mkdtemp(prefix="guided-event-"))
        db = str(self.dir / "event.db")
        self.output_dir = self.dir / "output"

        self.ledger = Ledger(db)
        self.ledger.ensure_funds(event)
        self.saver = open_checkpointer(db)
        self.mailbox = Mailbox(db)
        self.clock = Clock(db)

        directory = load_cafes(str(CAFE_DATA))
        self.directory_count = len(directory)
        self.ranking = rank_cafes(event, directory, limit=5)
        self.cafes = self.ranking[:2]
        self.cafe_names = {cafe["cafe_id"]: cafe["name"] for cafe in self.cafes}

        self.transcript = Transcript()
        self.schedule = ReplySchedule()
        self.next_due = {}
        self.vendor_log_seen = defaultdict(int)
        self.thread_logs = defaultdict(list)
        self.actions = []
        self.sponsor_notes = defaultdict(list)
        self.cafe_offers = {}
        self.status = "open"
        self.stage = "ready"
        self.day = 0
        self.booking = None
        self.booking_error = None
        self.decided = None

        self.vendors = DemoVendors(self)
        self.vendor_graph = build_graph(
            client=self.client,
            vendor=self.vendors,
            checkpointer=self.saver,
            event=event,
            track="catering",
            mailbox=self.mailbox,
            clock=self.clock,
            event_name=event["name"],
            delay_for=self.schedule.delay_for,
            drafter=outreach_drafter,
            contact_drafter=contact_drafter,
        )
        self.vendor_configs = {
            vendor_id: thread_config(event["name"], vendor_id)
            for vendor_id in VENDOR_IDS
        }

        self._plan_sponsors()

    # ---- setup -------------------------------------------------------------------------

    def _plan_sponsors(self):
        target = int(self.event.get("sponsorship_target_inr") or 0)
        floor = int(self.event.get("sponsorship_min_inr") or 0)
        self.sponsor_plan = {}
        if target <= 0 or not self.cafes:
            return
        held = self.cafes[0]
        self.sponsor_plan[held["cafe_id"]] = {
            "role": "held",
            "amount": max(0, min(5000, floor - 1)),
            "phase": "pitched",
            "due": 1,
        }
        for cafe in self.cafes[1:]:
            high = max(cafe["budget_range"])
            if high >= target:
                self.sponsor_plan[cafe["cafe_id"]] = {
                    "role": "confirmed",
                    "amount": target,
                    "phase": "pitched",
                    "due": 1,
                }
                break

    # ---- lifecycle ---------------------------------------------------------------------

    def start(self):
        """Discover cafes, send the first messages and deliver anything due today."""
        self.stage = "waiting"
        self._action(
            0,
            f"Read the brief: {self.event['people']} guests, "
            f"{self.event['date']}, catering budget "
            f"Rs {track_budget(self.event, 'catering'):,}.",
            "plan",
        )
        self._action(
            0,
            f"Scored {self.directory_count} cafes on interests, area, past sponsorship, "
            f"budget fit and footfall. Approached the top {len(self.cafes)}.",
            "search",
        )
        start_waiting(self.vendor_graph, self.event["name"], VENDOR_IDS)
        self._sync_vendor_logs(0)
        self._start_sponsors()
        self._tick(0)
        self.stage = "waiting"
        self._maybe_ready_for_decision()
        return self

    def advance(self, days=1):
        if self.status != "open":
            return self.day
        for _ in range(max(1, int(days))):
            if self.stage == "decision":
                break
            self._tick(1)
            self._advance_sponsors(self.day)
            self._maybe_ready_for_decision()
            if self.stage == "decision":
                break
        return self.day

    def advance_to_decision(self, limit=12):
        for _ in range(limit):
            if self.stage == "decision" or self.status != "open":
                break
            self.advance(1)
        return self.day

    def decide(self, decision):
        if self.stage != "decision":
            raise ValueError("the plan is not waiting for a decision")
        if decision not in ("approve", "reject"):
            raise ValueError("decision must be approve or reject")
        self.decided = decision
        if decision == "approve":
            self.status = "approved"
            try:
                if self.board()["shortlists"]["catering"]:
                    self.booking = book_catering(
                        self.event,
                        self.board()["shortlists"]["catering"],
                        self.ledger,
                        str(self.output_dir),
                    )
                    if self.booking:
                        po = self.booking["po"]
                        self._action(
                            self.day,
                            f"Booked {VENDOR_NAMES.get(po['vendor_id'], po['vendor_id'])} "
                            f"at Rs {po['price_per_head']}/head. PO {po['po_number']} written.",
                            "book",
                        )
                self._confirm_held_sponsors()
            except Exception as error:  # noqa: BLE001 - the page must show the reason
                self.booking_error = str(error)
                self._action(self.day, f"Booking failed: {error}", "error")
        else:
            self.status = "rejected"
            self._action(self.day, "You rejected the plan. Nothing was booked.", "decision")
        self.stage = "done"
        return self.board()

    def close(self):
        for closer in (self.saver.conn.close, self.ledger.close, self.mailbox.close, self.clock.close):
            try:
                closer()
            except Exception:
                pass
        shutil.rmtree(self.dir, ignore_errors=True)

    # ---- waiting engine ----------------------------------------------------------------

    def _tick(self, days):
        self.day, resumed = tick(
            self.vendor_graph,
            self.event["name"],
            VENDOR_IDS,
            self.mailbox,
            self.clock,
            days=days,
        )
        self._sync_vendor_logs(self.day)
        if resumed:
            names = ", ".join(VENDOR_NAMES.get(vendor_id, vendor_id) for vendor_id in resumed)
            self._action(
                self.day,
                f"Woke {len(resumed)} waiting thread(s): {names}. Only replies due today were delivered.",
                "mail",
            )
        return self.day

    def _sync_vendor_logs(self, day):
        for vendor_id, config in self.vendor_configs.items():
            values = self.vendor_graph.get_state(config).values or {}
            log = values.get("log") or []
            new_entries = log[self.vendor_log_seen[vendor_id] :]
            self.vendor_log_seen[vendor_id] = len(log)
            for entry in new_entries:
                self.thread_logs[vendor_id].append(entry)
                text = entry.split(":", 1)[1].strip() if ":" in entry else entry
                readable = self._readable_log(text)
                if readable:
                    self._action(day, readable, "vendor", vendor_id)

    @staticmethod
    def _readable_log(text):
        if text.startswith("outreach drafted"):
            return "Wrote a personalised first message."
        if text.startswith("outreach sent"):
            return "Sent the first message."
        if text.startswith("reply scheduled"):
            return "Scheduled the vendor's reply for a future simulated day."
        if text.startswith("reply delivered"):
            return "A due reply woke this thread."
        if text.startswith("classified as"):
            label = text.split("classified as", 1)[1].strip().split(" ", 1)[0]
            return f"Classified the reply as {label.replace('_', ' ')}."
        if text.startswith("extracted quote"):
            return "Read the quote: " + text.split("extracted quote:", 1)[1].strip()
        if text.startswith("routed to ask_followup"):
            return "The reply was missing a price, so the agent wrote a follow-up."
        if text.startswith("routed to chase"):
            return "No reply yet, so the agent scheduled a chase."
        if text.startswith("rule break"):
            return "Rule check: " + text.split("rule break:", 1)[1].strip()
        if text.startswith("joined"):
            return "Compared every quote."
        return ""

    # ---- sponsorship track -------------------------------------------------------------

    def _start_sponsors(self):
        package = self.event.get("sponsorship_package", "logo on the posters")
        target = int(self.event.get("sponsorship_target_inr") or 0)
        interests = ", ".join(self.event.get("audience_interests", [])[:3])
        for cafe in self.cafes:
            cafe_id = cafe["cafe_id"]
            plan = self.sponsor_plan.get(cafe_id)
            if not plan:
                continue
            body = (
                f"Hi {cafe['name']}, we are the team behind {self.event['name']} on "
                f"{self.event['date']}. We expect {self.event['people']} students interested "
                f"in {interests}. We are looking for a sponsorship partner for "
                f"{package}, and our target is Rs {target}. Could we send you a one-page brief?"
            )
            self.transcript.add(
                cafe_id, "sponsorship", "agent", "pitch", body, day=0, name=cafe["name"]
            )
            plan["phase"] = "waiting_first"
            plan["due"] = 1
        if self.sponsor_plan:
            self._action(
                0,
                f"Sent sponsorship pitches to {len(self.sponsor_plan)} ranked cafes.",
                "pitch",
            )

    def _advance_sponsors(self, day):
        # A plan can create another step on the same day, so loop until nothing is due.
        changed = True
        guard = 0
        while changed and guard < 20:
            changed = False
            guard += 1
            for cafe_id, plan in self.sponsor_plan.items():
                if plan.get("due") is None or plan["due"] > day:
                    continue
                phase = plan["phase"]
                if phase == "waiting_first":
                    self._sponsor_first_reply(cafe_id, day)
                    changed = True
                elif phase == "waiting_offer":
                    self._sponsor_offer(cafe_id, day)
                    changed = True
                elif phase == "waiting_final":
                    self._sponsor_final(cafe_id, day)
                    changed = True
                elif phase == "waiting_ack":
                    self._sponsor_ack(cafe_id, day)
                    changed = True

    def _sponsor_reply(self, cafe_id, body, day, note):
        cafe = next(c for c in self.cafes if c["cafe_id"] == cafe_id)
        self.transcript.add(
            cafe_id, "sponsorship", "vendor", "reply", body, day=day,
            name=cafe["name"], note=note,
        )
        self.sponsor_notes[cafe_id].append({"day": day, "text": note})

    def _sponsor_classify(self, cafe_id, body):
        try:
            result = classify_reply(
                body, client=self.client, label_set="sponsorship"
            )
            return f"Classified: {result.label.replace('_', ' ')}"
        except Exception:
            return "Classified: sponsorship reply"

    def _sponsor_first_reply(self, cafe_id, day):
        plan = self.sponsor_plan[cafe_id]
        cafe = next(c for c in self.cafes if c["cafe_id"] == cafe_id)
        if plan["role"] == "held":
            body = (
                "Thanks for reaching out. This could be interesting - please send the audience "
                "profile and the package details. We usually review those before committing."
            )
            self._sponsor_reply(cafe_id, body, day, self._sponsor_classify(cafe_id, body))
            details_body = (
                "Of course. Quick profile: "
                f"{self.event['people']} students, mostly interested in "
                f"{', '.join(self.event.get('audience_interests', [])[:3])}. The package includes "
                f"{self.event.get('sponsorship_package', 'logo on the posters')}. We are asking "
                f"for Rs {self.event.get('sponsorship_target_inr', 0)}. I can send the one-page "
                "deck today - would that work?"
            )
            self.transcript.add(
                cafe_id, "sponsorship", "agent", "details", details_body, day=day,
                name=cafe["name"],
            )
            self._action(day, f"Sent audience details and the package to {cafe['name']}.", "pitch")
            plan.update(phase="waiting_offer", due=day + 1)
            return

        body = (
            "This sounds like a good fit. We have worked with campus events before. "
            f"We can sponsor Rs {plan['amount']}. Happy to confirm the logo placement and "
            "the student stall."
        )
        self._sponsor_reply(cafe_id, body, day, self._sponsor_classify(cafe_id, body))
        self._confirm_sponsor(cafe_id, plan["amount"], day)
        self.transcript.add(
            cafe_id, "sponsorship", "agent", "ack",
            "That is wonderful - thank you. I will send the agreement and the logo specs today, "
            "and we will announce the partnership on Monday.",
            day=day, name=cafe["name"],
        )
        plan.update(phase="waiting_ack", due=day + 1)

    def _sponsor_offer(self, cafe_id, day):
        plan = self.sponsor_plan[cafe_id]
        cafe = next(c for c in self.cafes if c["cafe_id"] == cafe_id)
        amount = plan["amount"]
        body = (
            "Thanks for the details - that is helpful. "
            f"We can contribute Rs {amount} this quarter."
        )
        self._sponsor_reply(cafe_id, body, day, self._sponsor_classify(cafe_id, body))
        self.ledger.promise_sponsorship(self.event, cafe_id, amount)
        self._action(
            day,
            f"{cafe['name']} offered Rs {amount}; it is below the minimum. "
            "Recorded as tentative, never spendable.",
            "sponsor",
            cafe_id,
        )
        counter = (
            "I appreciate the offer. Rs "
            f"{amount} is below what we need to cover the event. Could you stretch to "
            f"Rs {self.event.get('sponsorship_target_inr', 0)}? That would include the stall "
            "and both social posts, and we can tag you in every announcement."
        )
        self.transcript.add(
            cafe_id, "sponsorship", "agent", "counter", counter, day=day, name=cafe["name"]
        )
        plan.update(phase="waiting_final", due=day + 1)

    def _sponsor_final(self, cafe_id, day):
        plan = self.sponsor_plan[cafe_id]
        cafe = next(c for c in self.cafes if c["cafe_id"] == cafe_id)
        amount = plan["amount"]
        body = (
            f"Rs {amount} is our final number for this quarter, I am afraid. "
            "We can still include the logo on the poster."
        )
        self._sponsor_reply(cafe_id, body, day, self._sponsor_classify(cafe_id, body))
        self.cafe_offers[cafe_id] = {
            "amount": amount,
            "status": "needs_approval",
            "cafe_name": cafe["name"],
            "committed": 0,
        }
        self._action(
            day,
            f"{cafe['name']} held at Rs {amount}. It needs your approval before it counts.",
            "sponsor",
            cafe_id,
        )
        plan["phase"] = "held"
        plan["due"] = None

    def _sponsor_ack(self, cafe_id, day):
        plan = self.sponsor_plan[cafe_id]
        cafe = next(c for c in self.cafes if c["cafe_id"] == cafe_id)
        body = (
            "Perfect. Our marketing lead will send the logo files by Friday. "
            "Looking forward to it."
        )
        self._sponsor_reply(cafe_id, body, day, self._sponsor_classify(cafe_id, body))
        plan["phase"] = "confirmed"
        plan["due"] = None

    def _confirm_sponsor(self, cafe_id, amount, day):
        cafe = next(c for c in self.cafes if c["cafe_id"] == cafe_id)
        self.ledger.confirm_sponsorship(self.event, cafe_id, amount)
        agreement = build_agreement(
            self.event, cafe, amount, self.event.get("sponsorship_package", "")
        )
        write_agreement(agreement, str(self.output_dir))
        self.cafe_offers[cafe_id] = {
            "amount": amount,
            "status": "confirmed",
            "cafe_name": cafe["name"],
            "committed": amount,
        }
        self._action(
            day,
            f"{cafe['name']} confirmed Rs {amount}. The agreement is in the documents tab.",
            "sponsor",
            cafe_id,
        )

    def _confirm_held_sponsors(self):
        for cafe_id, offer in self.cafe_offers.items():
            if offer["status"] != "needs_approval":
                continue
            cafe = next(c for c in self.cafes if c["cafe_id"] == cafe_id)
            amount = offer["amount"]
            self.ledger.confirm_sponsorship(self.event, cafe_id, amount)
            agreement = build_agreement(
                self.event, cafe, amount, self.event.get("sponsorship_package", "")
            )
            write_agreement(agreement, str(self.output_dir))
            offer["status"] = "confirmed"
            offer["committed"] = amount
            self._action(
                self.day,
                f"On your approval, {cafe['name']}'s held Rs {amount} became confirmed income.",
                "sponsor",
                cafe_id,
            )

    # ---- state for the page ------------------------------------------------------------

    def vendor_state(self, vendor_id):
        return self.vendor_graph.get_state(self.vendor_configs[vendor_id]).values or {}

    def vendor_rows(self):
        rows = []
        for vendor_id in VENDOR_IDS:
            values = self.vendor_state(vendor_id)
            config = self.vendor_configs[vendor_id]
            waiting = waiting_payload(self.vendor_graph, config) is not None
            pending = pending_payload(self.vendor_graph, config)
            quote = values.get("quote") or {}
            rows.append(
                {
                    "thread_id": vendor_id,
                    "track": "catering",
                    "name": VENDOR_NAMES.get(vendor_id, vendor_id),
                    "status": values.get("status", "not started"),
                    "price_per_head": quote.get("price_per_head"),
                    "advance_pct": quote.get("advance_pct"),
                    "flags": values.get("flags", []),
                    "waiting": waiting,
                    "pending": pending["kind"] if pending else "",
                    "due": self.next_due.get(vendor_id) if waiting else None,
                    "last_event": self._last_event(vendor_id),
                }
            )
        return rows

    def cafe_rows(self):
        rows = []
        for cafe in self.cafes:
            plan = self.sponsor_plan.get(cafe["cafe_id"])
            if not plan:
                continue
            offer = self.cafe_offers.get(cafe["cafe_id"], {})
            status = offer.get("status") or plan["phase"]
            rows.append(
                {
                    "thread_id": cafe["cafe_id"],
                    "track": "sponsorship",
                    "name": cafe["name"],
                    "status": status,
                    "offer": offer.get("amount"),
                    "committed": offer.get("committed", 0),
                    "waiting": plan.get("due") is not None,
                    "due": plan.get("due"),
                    "last_event": self._last_event(cafe["cafe_id"]),
                }
            )
        return rows

    def _last_event(self, thread_id):
        events = self.transcript.for_thread(thread_id, up_to_day=self.day)
        return events[-1] if events else None

    def unread(self, thread_id):
        events = self.transcript.for_thread(thread_id, up_to_day=self.day)
        return sum(
            1
            for event in events
            if event["role"] == "vendor" and event["day"] == self.day
        )

    def _vendor_terminal(self):
        for vendor_id in VENDOR_IDS:
            values = self.vendor_state(vendor_id)
            if not values or values.get("status") not in TERMINAL_VENDOR_STATUSES:
                return False
        return True

    def _sponsors_terminal(self):
        return all(
            plan["phase"] in {"held", "confirmed"}
            for plan in self.sponsor_plan.values()
        )

    def _maybe_ready_for_decision(self):
        if self.status != "open":
            return False
        if self._vendor_terminal() and self._sponsors_terminal():
            self.stage = "decision"
            self._action(
                self.day,
                "Every thread is settled. Paused once for your approval.",
                "decision",
            )
            return True
        return False

    def board(self):
        results = []
        for row in self.vendor_rows():
            results.append(
                {
                    "track": "catering",
                    "vendor_id": row["thread_id"],
                    "status": row["status"],
                    "quote": (
                        {
                            "price_per_head": row["price_per_head"],
                            "advance_pct": row["advance_pct"],
                        }
                        if row["price_per_head"]
                        else None
                    ),
                    "flags": row["flags"],
                }
            )
        for row in self.cafe_rows():
            results.append(
                {
                    "track": "sponsorship",
                    "cafe_id": row["thread_id"],
                    "cafe_name": row["name"],
                    "status": row["status"],
                    "offer_inr": row["offer"],
                    "committed_inr": row["committed"],
                    "flags": ["below_minimum"] if row["status"] == "needs_approval" else [],
                }
            )

        quotes = []
        for row in self.vendor_rows():
            if row["price_per_head"] and row["status"] in ELIGIBLE:
                quotes.append(
                    {
                        "vendor_id": row["thread_id"],
                        "price_per_head": row["price_per_head"],
                        "advance_pct": row["advance_pct"],
                        "status": row["status"],
                    }
                )
        sponsors = [
            {
                "cafe_id": cafe_id,
                "cafe_name": offer["cafe_name"],
                "status": offer["status"],
                "offer_inr": offer["amount"],
                "committed_inr": offer["committed"],
                "flags": ["below_minimum"] if offer["status"] == "needs_approval" else [],
            }
            for cafe_id, offer in sorted(
                self.cafe_offers.items(),
                key=lambda item: (-item[1]["committed"], item[0]),
            )
            if offer["status"] in {"confirmed", "needs_approval", "interested"}
        ]
        pending = None
        if self.stage == "decision":
            pending = {
                "kind": "event_plan",
                "catering": shortlist(quotes),
                "sponsorship": sponsors,
                "options": ["approve", "reject"],
            }
        return {
            "status": self.status,
            "decision": self.decided or "",
            "results": results,
            "shortlists": {"catering": shortlist(quotes), "sponsorship": sponsors},
            "pending": pending,
        }

    # ---- log ---------------------------------------------------------------------------

    def _action(self, day, text, kind, thread_id=""):
        self.actions.append(
            {"day": int(day), "text": text, "kind": kind, "thread_id": thread_id}
        )


def build_guided_demo(event=None, *, live=False):
    from src.event_spec import load_event

    event = event or load_event(str(SPEC_PATH))
    demo = GuidedDemo(event, live=live)
    try:
        return demo.start()
    except Exception:
        demo.close()
        raise
