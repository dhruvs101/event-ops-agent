"""The Streamlit page for the event-ops agent.

The page is deliberately a story, not a table dump:

    you describe the event -> the agent searches and ranks cafes -> it messages every
    vendor and cafe -> a chat transcript shows each reply and what the agent understood ->
    one approval card explains the consequences -> the money and documents follow.

Run from the project root:

    streamlit run ui/app.py

Replay mode is the default: scripted vendors and cafes, a keyword classifier, no key and no
network. The sidebar can switch classification/extraction to Groq when GROQ_API_KEY is set.
Nothing here sends a real message, takes a real payment or signs a real agreement.
"""
import datetime as dt
import os
import shutil
import sys
import tempfile
import threading
import time
from collections import defaultdict
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.booking import book_catering
from src.cafes import load_cafes
from src.dashboard import ledger_board, rupees, supervisor_board
from src.discovery import rank_cafes
from src.event_spec import load_event, track_budget
from src.graph import build_graph
from src.ledger import Ledger
from src.offline_client import offline_client
from src.persistence import open_checkpointer
from src.personas import personas_for
from src.runner import decide, thread_config
from src.streaming import stream_updates
from src.supervisor import build_supervisor_graph, new_supervisor_state
from src import guided_demo as guided
from ui import workspace as workspace_ui

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "spec" / "event.json"
CAFE_DATA = ROOT / "data" / "cafes.json"

VENDOR_IDS = ["cat_01", "cat_02", "cat_03"]
VENDOR_NAMES = {persona.vendor_id: persona.name for persona in personas_for("catering")}
AREAS = ["north", "south", "east", "west", "central"]

KIND_LABELS = {
    "outreach": "first message",
    "pitch": "sponsorship pitch",
    "followup": "follow-up",
    "chase": "chase-up",
    "counter": "counter-offer",
    "details": "details",
    "ack": "confirmation",
}

STATUS_LABELS = {
    "quoted": "quoted",
    "confirmed": "confirmed",
    "needs_approval": "held for you",
    "interested": "offer received",
    "declined": "declined",
    "dropped": "dropped",
    "tentative": "tentative",
    "needs_review": "needs review",
    "approved_exception": "approved exception",
    "needs_negotiation": "negotiating",
}

FLAG_LABELS = {
    "below_minimum": "below your minimum",
    "over_budget": "over the track budget",
    "advance_above_limit": "advance above the limit",
    "amount_missing": "the offer had no amount",
    "negotiation_failed": "negotiation did not fix it",
}


# --- simulation plumbing -----------------------------------------------------------------


class Transcript:
    """Record every message the scripted counterparties send or receive.

    Vendor and cafe threads can run in parallel inside the supervisor, so the sequence
    counter is guarded. The UI can then replay one thread at a time in the order it
    actually happened.
    """

    def __init__(self):
        self.events = []
        self._sequence = 0
        self._lock = threading.Lock()

    def add(self, thread_id, track, role, kind, body):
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
                }
            )

    def for_thread(self, thread_id):
        return [event for event in self.events if event["thread_id"] == thread_id]


def _catering_prices(event):
    """Quotes calibrated to the catering budget, so any intake still reaches a decision.

    The demo is a simulation: the point is to compare vendors, not to hardcode one price.
    The cheapest vendor is always below the cap, with enough spread to make a shortlist.
    """
    cap = track_budget(event, "catering")
    people = max(1, int(event["people"]))
    base = max(1, cap // people)
    return {
        "cat_01": min(260, max(1, round(base * 0.95))),
        "cat_02": min(240, max(1, round(base * 0.87))),
        "cat_03": min(290, max(1, round(base * 0.98))),
    }


class ReplayVendors:
    """Three caterers in a local directory. One needs a follow-up before quoting."""

    def __init__(self, event, transcript):
        self.transcript = transcript
        self.prices = _catering_prices(event)
        self.advances = {"cat_01": 20, "cat_02": 25, "cat_03": 30}

    def send(self, vendor_id, kind, body):
        self.transcript.add(vendor_id, "catering", "agent", kind, body)

    def reply(self, vendor_id, conversation):
        turns = sum(1 for message in conversation if message.get("role") == "agent")
        price = self.prices.get(vendor_id, max(self.prices.values()))
        advance = self.advances.get(vendor_id, 20)
        if vendor_id == "cat_02" and turns == 1:
            text = (
                "Thanks for the note. We are checking our calendar and will send our "
                "rates shortly."
            )
        else:
            text = f"Rs {price} per head, {advance}% advance."
        self.transcript.add(vendor_id, "catering", "vendor", "reply", text)
        return text


class ReplayCafes:
    """Two scripted cafes: one confirms, one lowballs and asks for details first."""

    def __init__(self, event, cafes, transcript):
        self.transcript = transcript
        self.target = int(event.get("sponsorship_target_inr", 0))
        self.floor = int(event.get("sponsorship_min_inr", 0))
        self.order = [cafe["cafe_id"] for cafe in cafes]
        self.held_id = self.order[0] if self.order else None
        self.confirmed_id = self.order[1] if len(self.order) > 1 else None
        # Always below the operator's floor, so the approval has a real consequence.
        self.held_offer = max(0, min(5000, self.floor - 1))

    def send(self, cafe_id, kind, body):
        self.transcript.add(cafe_id, "sponsorship", "agent", kind, body)

    def reply(self, cafe_id, conversation):
        agent_turns = [m for m in conversation if m.get("role") == "agent"]
        kind = agent_turns[-1].get("kind", "pitch") if agent_turns else "pitch"
        if cafe_id == self.held_id:
            if kind == "pitch":
                text = "Please send the audience details and the package first."
            elif kind == "details":
                # No word "details" in this reply: the offline classifier would otherwise
                # read it as another request for information and never reach the offer.
                text = f"Thank you. We can sponsor Rs {self.held_offer}."
            elif kind == "counter":
                text = f"Rs {self.held_offer} is our final offer this quarter."
            else:
                text = f"Sorry for the delay. We can sponsor Rs {self.held_offer}."
        else:
            text = f"We are interested. We can sponsor Rs {self.target}."
        self.transcript.add(cafe_id, "sponsorship", "vendor", "reply", text)
        return text


def has_groq_key():
    return bool(os.getenv("GROQ_API_KEY"))


def build_demo(event=None, live=False):
    """A complete two-track event on a fresh temporary database.

    Replay is the default for every caller, including tests. The page passes the sidebar
    toggle explicitly; `UI_LIVE=1` only changes that toggle's starting position.
    """
    if event is None:
        event = load_event(str(SPEC_PATH))

    tmp = Path(tempfile.mkdtemp(prefix="ui-event-"))
    db = str(tmp / "event.db")
    directory = load_cafes(str(CAFE_DATA))
    ranking = rank_cafes(event, directory, limit=5)
    approached = ranking[:2]
    ledger = Ledger(db)
    ledger.ensure_funds(event)
    saver = open_checkpointer(db)
    transcript = Transcript()
    vendors = ReplayVendors(event, transcript)
    cafes = ReplayCafes(event, approached, transcript)
    client = None if live else offline_client()

    vendor_graph = build_graph(
        client=client,
        vendor=vendors,
        event=event,
        track="catering",
    )
    graph = build_supervisor_graph(
        event=event,
        event_name=event["name"],
        vendor_graph=vendor_graph,
        cafes=approached,
        cafe_service=cafes,
        ledger=ledger,
        sponsor_client=client,
        out_dir=str(tmp / "output"),
        pitcher=lambda event, cafe: {
            "subject": f"{event['name']} sponsorship",
            "body": (
                f"Hello {cafe['name']}, we are organising {event['name']} for "
                f"{event['people']} students and would like to talk about sponsorship."
            ),
        },
        checkpointer=saver,
    )
    state = new_supervisor_state(event, event["name"], VENDOR_IDS, approached)
    config = thread_config(event["name"], "event")
    return {
        "graph": graph,
        "ledger": ledger,
        "saver": saver,
        "config": config,
        "state": state,
        "event": event,
        "cafes": approached,
        "ranking": ranking,
        "directory_count": len(directory),
        "transcript": transcript,
        "vendor_prices": vendors.prices,
        "cafe_names": {cafe["cafe_id"]: cafe["name"] for cafe in approached},
        "live": live,
        "dir": tmp,
        "log": [],
        "decided": None,
        "booking": None,
        "booking_error": None,
        "played": False,
    }


def close_demo(demo):
    try:
        demo["saver"].conn.close()
    except Exception:
        pass
    try:
        demo["ledger"].close()
    except Exception:
        pass
    shutil.rmtree(demo["dir"], ignore_errors=True)


def run_event(demo):
    lines = demo["log"]
    for node, update in stream_updates(demo["graph"], demo["state"], demo["config"]):
        for entry in (update or {}).get("log") or []:
            lines.append(f"{node}: {entry}")


def decide_plan(demo, decision):
    """Resume the paused graph, then book the cheapest caterer on approval."""
    state = decide(demo["graph"], demo["config"], {"decision": decision})
    demo["decided"] = state.get("status", decision)
    demo["log"].append(f"operator: {decision}")
    if decision == "approve":
        try:
            demo["booking"] = book_catering(
                demo["event"],
                state["shortlists"]["catering"],
                demo["ledger"],
                str(demo["dir"] / "output"),
            )
            if demo["booking"]:
                po = demo["booking"]["po"]
                demo["log"].append(
                    f"booking: {po['vendor_id']} booked, PO {po['po_number']} "
                    f"for Rs {po['total']}"
                )
        except Exception as error:  # noqa: BLE001 - the page must show the reason, not crash
            demo["booking_error"] = str(error)
    else:
        demo["log"].append("booking: none (plan rejected)")
    return state


# --- small view helpers ------------------------------------------------------------------


def vendor_name(vendor_id):
    return VENDOR_NAMES.get(vendor_id, vendor_id)


def human_status(status):
    return STATUS_LABELS.get(status, (status or "unknown").replace("_", " "))


def thread_entries(log, thread_id):
    return [entry for entry in log if entry.startswith(f"{thread_id}:")]


def _attempt(text):
    if "(attempt " in text:
        return text.split("(attempt ", 1)[1].split(")", 1)[0]
    return "?"


def thread_notes(log, thread_id):
    """The agent's reasoning, in the same order it happened, without the chat text."""
    notes = []
    for entry in thread_entries(log, thread_id):
        text = entry.split(":", 1)[1].strip()
        if text.startswith("classified as"):
            label = text.split("classified as", 1)[1].strip().split(" ", 1)[0]
            notes.append(f"Classified: {label.replace('_', ' ')}")
        elif text.startswith("extracted quote:"):
            notes.append("Read quote: " + text.split("extracted quote:", 1)[1].strip())
        elif text.startswith("routed to ask_followup"):
            notes.append(f"Follow-up sent (attempt {_attempt(text)})")
        elif text.startswith("routed to chase"):
            notes.append(f"Chased again (attempt {_attempt(text)})")
        elif text.startswith("counter offered:"):
            notes.append("Counter-offer: " + text.split("counter offered:", 1)[1].strip())
        elif text.startswith("offer Rs"):
            notes.append("Offer: " + text.split("offer ", 1)[1].strip())
        elif text.startswith("rule break:"):
            flags = text.split("rule break:", 1)[1].strip()
            readable = ", ".join(
                FLAG_LABELS.get(flag.strip(), flag.strip()) for flag in flags.split(",")
            )
            notes.append("Rule check: " + readable)
        elif text.startswith("tentative Rs"):
            notes.append("Tentative offer recorded (never spendable)")
        elif text.startswith("confirmed Rs"):
            notes.append("Confirmed: " + text.split("confirmed ", 1)[1].strip())
        elif text.startswith("sent details"):
            notes.append("Sent audience and package details")
        elif text.startswith("sent counter"):
            notes.append("Counter-offer sent")
        elif text.startswith("pitch drafted"):
            notes.append("Pitch written and sent")
        elif text.startswith("outreach sent"):
            notes.append("First message sent")
        elif text.startswith("handed to the operator"):
            notes.append("Held for your decision")
        elif text.startswith("no reply"):
            notes.append("No reply yet")
        elif text.startswith("could not extract"):
            notes.append("Could not read a quote: " + text.split("(", 1)[-1].rstrip(")"))
    # The same step can appear once from the thread and once from the joined log.
    seen = set()
    unique = []
    for note in notes:
        if note not in seen:
            seen.add(note)
            unique.append(note)
    return unique


def render_bubbles(events, name):
    parts = []
    for event in events:
        side = "agent" if event["role"] == "agent" else "vendor"
        who = "Agent" if side == "agent" else name
        kind = KIND_LABELS.get(event.get("kind", ""), "")
        if side == "agent" and kind:
            who = f"{who} · {kind}"
        parts.append(
            f'<div class="chat {side}"><div class="bubble-wrap">'
            f'<div class="who">{escape(who)}</div>'
            f'<div class="bubble">{escape(event["body"])}</div>'
            f"</div></div>"
        )
    return '<div class="chatwrap">' + "".join(parts) + "</div>"


def render_step(step, label, state):
    mark = {"done": "✓", "active": "●", "bad": "×", "idle": "○"}[state]
    return (
        f'<div class="step {state}"><div class="step-mark">{mark}</div>'
        f'<div><div class="step-no">Step {step}</div>'
        f'<div class="step-label">{escape(label)}</div></div></div>'
    )


def render_pipeline(demo, board):
    status = board.get("status", "open")
    pending = bool(board.get("pending"))
    cafe_count = len(demo["cafes"])
    if status == "approved":
        approval, booking = "done", "done"
    elif status == "rejected":
        approval, booking = "bad", "idle"
    else:
        approval, booking = ("active" if pending else "idle"), "idle"

    palette = {
        "you": ("#dce9ff", "#2f6db3"),
        "done": ("#e3f4ea", "#2e8b57"),
        "active": ("#fff1c9", "#d99a00"),
        "idle": ("#eef3f9", "#b9c6d6"),
        "bad": ("#fde8e8", "#c0392b"),
    }

    def node(key, label, state, font=11):
        fill, line = palette[state]
        return (
            f'{key} [label="{label}", fillcolor="{fill}", color="{line}", '
            f'fontsize={font}, penwidth=1.4];'
        )

    dot = f"""
    digraph workflow {{
      graph [rankdir=LR, bgcolor="transparent", pad="0.25", nodesep="0.38", ranksep="0.55"];
      node [shape=box, style="rounded,filled", fontname="Helvetica", fontcolor="#1b2430"];
      edge [color="#9db0c9", arrowsize=0.7, fontname="Helvetica", fontsize=9, fontcolor="#6b7a90"];
      {node("you", "You\\nplan the event", "you")}
      {node("sup", "Supervisor\\nread the brief", "done")}
      {node("cat", f"Catering\\n{len(VENDOR_IDS)} vendors", "done")}
      {node("find", "Find + rank\\ncafes", "done")}
      {node("spo", f"Sponsorship\\n{cafe_count} cafes", "done")}
      {node("join", "Join\\ncompare offers", "done")}
      {node("appr", "Your approval\\none decision", approval, 12)}
      {node("book", "Book caterer\\n+ ledger", booking)}
      you -> sup;
      sup -> cat [label="message"];
      sup -> find [label="search"];
      find -> spo [label="message"];
      cat -> join;
      spo -> join;
      join -> appr;
      appr -> book [label="approve"];
    }}
    """
    st.graphviz_chart(dot, width="stretch", alt="Pipeline from planning to approval and booking")


def budget_bar(label, amount, total, color):
    percent = min(100, round(100 * amount / total)) if total else 0
    return (
        f'<div class="money-row"><div class="money-label">{escape(label)}</div>'
        f'<div class="money-track"><div class="money-fill" style="width:{percent}%;'
        f'background:{color}"></div></div>'
        f'<div class="money-value">{rupees(amount)}</div></div>'
    )


def money_rows(demo):
    ledger = ledger_board(demo["ledger"], demo["event"])
    entries = ledger["entries"]
    confirmed = {entry["note"] for entry in entries if entry["kind"] == "sponsorship_confirmed"}
    money_in = [
        ("Starting budget", ledger["balance"] - ledger["sponsorship_income"] + ledger["committed"])
    ]
    for entry in entries:
        if entry["kind"] == "sponsorship_confirmed":
            name = demo["cafe_names"].get(entry["note"], entry["note"])
            money_in.append((f"Sponsorship · {name}", entry["amount"]))
    money_out = []
    for entry in entries:
        if entry["kind"] == "commitment":
            name = vendor_name(entry["note"])
            money_out.append((f"Catering · {name}", entry["amount"]))
    tentative_note = ""
    if ledger["tentative"]:
        if any(
            entry["kind"] == "sponsorship_tentative" and entry["note"] in confirmed
            for entry in entries
        ):
            tentative_note = (
                f"{rupees(ledger['tentative'])} was tentative earlier. It is counted only "
                "once, after your approval turned it into confirmed income."
            )
        else:
            tentative_note = (
                f"{rupees(ledger['tentative'])} is a tentative promise. It is tracked but "
                "never spendable."
            )
    return ledger, money_in, money_out, tentative_note


# --- sections ----------------------------------------------------------------------------


def render_intake(live_mode):
    spec = load_event(str(SPEC_PATH))
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">SIMULATED WORKFLOW</div>
          <div class="hero-title">Plan the event. The agent does the chasing.</div>
          <div class="hero-text">
            Set the budget and the sponsorship goal. The agent finds cafes, ranks them,
            messages three caterers and the best cafes, chases missing replies, compares
            offers, and stops once for your approval.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        render_step(1, "Your plan", "active")
        + render_step(2, "Search + outreach", "idle")
        + render_step(3, "Compare offers", "idle")
        + render_step(4, "Your approval", "idle"),
        unsafe_allow_html=True,
    )

    with st.form("event-plan"):
        st.markdown("#### Your event")
        left, right = st.columns(2)
        with left:
            name = st.text_input("Event name", value=spec["name"])
            event_date = st.date_input(
                "Date", value=dt.date.fromisoformat(spec["date"])
            )
            people = st.number_input(
                "Guests", min_value=1, max_value=5000, value=int(spec["people"]), step=5
            )
            area = st.selectbox(
                "Area",
                AREAS,
                index=AREAS.index(spec.get("area", "north")),
            )
        with right:
            budget = st.number_input(
                "Total budget (Rs)", min_value=1000, max_value=10_000_000,
                value=int(spec["budget_inr"]), step=1000,
            )
            target = st.number_input(
                "Sponsorship goal (Rs)", min_value=100, max_value=10_000_000,
                value=int(spec["sponsorship_target_inr"]), step=500,
            )
            floor = st.number_input(
                "Minimum offer you would accept (Rs)", min_value=100,
                max_value=10_000_000,
                value=int(spec["sponsorship_min_inr"]), step=500,
            )
            share = st.slider(
                "Catering share of the total budget (%)",
                min_value=30, max_value=70,
                value=int(round(spec["budget_shares"]["catering"] * 100)),
                step=5,
            )
        st.caption(
            "The budget splits into catering, decor & goodies, and a 15% reserve. "
            "Every quote and rule is computed from these numbers."
        )
        submitted = st.form_submit_button("Start planning →", type="primary")

    if submitted:
        event, errors = make_event(
            spec,
            name=name,
            event_date=event_date,
            people=people,
            budget=budget,
            target=target,
            floor=floor,
            area=area,
            share_pct=share,
        )
        if errors:
            for error in errors:
                st.error(error)
            return
        demo = None
        try:
            with st.spinner("Finding cafes, messaging vendors and collecting replies..."):
                demo = build_demo(event, live=live_mode)
                run_event(demo)
        except Exception as error:  # noqa: BLE001 - show the failure instead of a traceback
            if demo is not None:
                close_demo(demo)
            st.error(f"Could not run the plan: {error}")
        else:
            st.session_state.demo = demo
            st.rerun()


def make_event(spec, *, name, event_date, people, budget, target, floor, area, share_pct):
    errors = []
    name = (name or "").strip()
    if not name:
        errors.append("Give the event a name.")
    if len(name) > 80:
        errors.append("Keep the event name under 80 characters.")
    share = round(share_pct / 100, 2)
    reserve = 0.15
    decor = round(1.0 - share - reserve, 2)
    if decor < 0:
        errors.append("The catering share is too high to leave room for decor and reserve.")
    if int(floor) > int(target):
        errors.append("The minimum offer cannot be higher than the sponsorship goal.")
    event = dict(spec)
    event.update(
        {
            "name": name,
            "people": int(people),
            "budget_inr": int(budget),
            "date": event_date.isoformat(),
            "area": area,
            "sponsorship_target_inr": int(target),
            "sponsorship_min_inr": int(floor),
            "budget_shares": {
                "catering": share,
                "decor_goodies": decor,
                "reserve": reserve,
            },
        }
    )
    if track_budget(event, "catering") < event["people"]:
        errors.append(
            "The catering budget is too small: leave at least Rs 1 per guest for catering."
        )
    return event, errors


def render_header(demo, board):
    status = board.get("status", "open")
    pending = bool(board.get("pending"))
    if pending:
        state, label = "active", "Waiting for one approval"
    elif status == "approved":
        state, label = "done", "Approved and booked"
    elif status == "rejected":
        state, label = "bad", "Plan rejected"
    else:
        state, label = "idle", human_status(status)
    mode = "Live classifier (Groq)" if demo["live"] else "Replay (no key, deterministic)"
    st.markdown(
        f"""
        <div class="statusline {state}">
          <span class="dot"></span><b>{escape(label)}</b>
          <span class="muted">· {escape(demo["event"]["name"])} · {mode}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_event_summary(demo):
    event = demo["event"]
    catering_budget = track_budget(event, "catering")
    columns = st.columns(6)
    columns[0].metric("Guests", f"{event['people']:,}")
    columns[1].metric("Date", event["date"])
    columns[2].metric("Total budget", rupees(event["budget_inr"]))
    columns[3].metric("Catering budget", rupees(catering_budget))
    columns[4].metric("Sponsorship goal", rupees(event["sponsorship_target_inr"]))
    columns[5].metric("Minimum offer", rupees(event["sponsorship_min_inr"]))
    st.caption(
        f"Area: {event['area']} · sponsorship package: "
        f"{event.get('sponsorship_package', 'logo on the posters')}"
    )


def render_steps(demo, board):
    status = board.get("status", "open")
    pending = bool(board.get("pending"))
    approval = "active" if pending else ("done" if status == "approved" else "bad")
    if status == "rejected":
        approval = "bad"
    st.markdown(
        render_step(1, "You set the plan", "done")
        + render_step(2, "Search + outreach", "done")
        + render_step(3, "Compare offers", "done")
        + render_step(4, "Your approval", approval),
        unsafe_allow_html=True,
    )


def render_story(demo, board):
    results = board.get("results", [])
    catering = [r for r in results if r.get("track") == "catering"]
    shortlists = board.get("shortlists", {})
    # The shortlist is the live view: after approval a held sponsor is mutated to confirmed
    # here, while `results` still shows the status the thread ended with.
    sponsors = shortlists.get("sponsorship") or [
        r for r in results if r.get("track") == "sponsorship"
    ]
    quoted = [r for r in catering if r.get("quote")]
    followed_up = [
        vendor_id
        for vendor_id in VENDOR_IDS
        if any("ask_followup" in entry for entry in thread_entries(demo["log"], vendor_id))
    ]
    cheapest = (shortlists.get("catering") or [None])[0]
    lines = []

    lines.append(
        f"Scored **{demo['directory_count']} cafes** in the local directory on shared "
        f"interests, area, past sponsorship, budget fit and footfall, and approached the "
        f"top **{len(demo['cafes'])}**."
    )
    if quoted:
        names = ", ".join(
            f"{vendor_name(r['vendor_id'])} ({rupees((r.get('quote') or {}).get('price_per_head'))}/head)"
            for r in quoted
        )
        sentence = f"Messaged **{len(VENDOR_IDS)} caterers**. Quotes came from {names}."
        if followed_up:
            sentence += (
                " "
                + ", ".join(vendor_name(v) for v in followed_up)
                + " did not quote on the first message, so the agent sent a follow-up."
            )
        lines.append(sentence)

    if cheapest:
        people = demo["event"]["people"]
        total = cheapest["price_per_head"] * people
        lines.append(
            f"Compared the quotes. The cheapest clean quote is "
            f"**{vendor_name(cheapest['vendor_id'])} at "
            f"{rupees(cheapest['price_per_head'])}/head** "
            f"({rupees(total)} for {people} guests)."
        )

    confirmed = [s for s in sponsors if s.get("status") == "confirmed"]
    held = [s for s in sponsors if s.get("status") == "needs_approval"]
    if confirmed:
        lines.append(
            "Sponsorship confirmed: "
            + ", ".join(
                f"**{s.get('cafe_name', s['cafe_id'])}** "
                f"({rupees(s.get('committed_inr') or s.get('offer_inr'))})"
                for s in confirmed
            )
            + "."
        )
    if held:
        names = ", ".join(
            f"**{s.get('cafe_name', s['cafe_id'])}** ({rupees(s.get('offer_inr'))})"
            for s in held
        )
        lines.append(
            f"{names} offered less than your {rupees(demo['event']['sponsorship_min_inr'])} "
            "minimum, so the offer is held instead of being counted."
        )

    if board.get("pending"):
        lines.append("The run is paused at **one decision**: approve or reject the plan.")
    elif board.get("status") == "approved":
        lines.append("You approved. The cheapest caterer was booked and held offers were confirmed.")
    elif board.get("status") == "rejected":
        lines.append("You rejected the plan. Nothing was booked.")

    st.markdown("\n".join(f"- {line}" for line in lines))


def render_ranking(demo, board):
    results = board.get("results", [])
    by_cafe = {
        result["cafe_id"]: result
        for result in results
        if result.get("track") == "sponsorship"
    }
    shortlist = {
        sponsor["cafe_id"]: sponsor
        for sponsor in board.get("shortlists", {}).get("sponsorship", [])
    }
    approached = {cafe["cafe_id"] for cafe in demo["cafes"]}

    st.markdown("#### Finding cafes")
    st.caption(
        f"Top 5 of {demo['directory_count']} cafes in the local directory. The score is "
        "deterministic and named part by part. A cafe whose range cannot reach your goal is "
        "ranked after every cafe that can, whatever its other scores."
    )
    columns = st.columns(2)
    for position, cafe in enumerate(demo["ranking"], 1):
        result = shortlist.get(cafe["cafe_id"]) or by_cafe.get(cafe["cafe_id"], {})
        status = result.get("status")
        chips = []
        if cafe["cafe_id"] in approached:
            chips.append('<span class="chip blue">approached</span>')
        else:
            chips.append('<span class="chip grey">not approached</span>')
        if status:
            chips.append(f'<span class="chip">{escape(human_status(status))}</span>')
        if not cafe["reaches_target"]:
            chips.append('<span class="chip amber">under target range</span>')
        components = cafe["components"]
        bars = []
        for label, value, maximum in [
            ("interests", components["interest"], 12),
            ("area", components["area"], 6),
            ("past sponsor", components["past_sponsor"], 5),
            ("budget fit", components["budget"], 8),
            ("footfall", components["reach"], 10),
        ]:
            percent = round(100 * value / maximum) if maximum else 0
            bars.append(
                f'<div class="comp-row"><span>{label}</span>'
                f'<div class="mini"><div style="width:{percent}%"></div></div>'
                f"<span>{value}</span></div>"
            )
        low, high = cafe["budget_range"]
        with columns[(position - 1) % 2]:
            st.markdown(
                f"""
                <div class="card rank-card">
                  <div class="rank-head">
                    <span class="rank-no">{position}</span>
                    <span class="rank-name">{escape(cafe['name'])}</span>
                    <span class="score">{cafe['score']} pts</span>
                  </div>
                  <div class="muted">{escape(cafe['area'])} · footfall {cafe['footfall']:,}
                    · range {rupees(low)}–{rupees(high)}</div>
                  <div class="chips">{''.join(chips)}</div>
                  {''.join(bars)}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Caterers contacted")
    vendor_columns = st.columns(len(VENDOR_IDS))
    for column, vendor_id in zip(vendor_columns, VENDOR_IDS):
        result = next(
            (r for r in results if r.get("vendor_id") == vendor_id), {}
        )
        quote = result.get("quote") or {}
        price = quote.get("price_per_head")
        advance = quote.get("advance_pct")
        detail = f"{rupees(price)}/head" if price else "no quote yet"
        if advance is not None:
            detail += f" · {advance}% advance"
        column.markdown(
            f"""
            <div class="card small-card">
              <b>{escape(vendor_name(vendor_id))}</b>
              <div class="muted">{detail}</div>
              <div class="chip">{escape(human_status(result.get('status', 'contacted')))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_conversations(demo, animate):
    st.markdown("#### The conversations")
    st.caption(
        "Every message below is simulated. The bubbles are what was sent and received; the "
        "chips underneath are what the classifier and the rules understood."
    )
    by_thread = defaultdict(list)
    for event in demo["transcript"].events:
        by_thread[event["thread_id"]].append(event)

    vendor_threads = [vid for vid in VENDOR_IDS if by_thread.get(vid)]
    cafe_threads = [
        cafe["cafe_id"] for cafe in demo["cafes"] if by_thread.get(cafe["cafe_id"])
    ]
    tab_catering, tab_sponsorship = st.tabs(
        [f"Catering · {len(vendor_threads)} threads", f"Sponsorship · {len(cafe_threads)} threads"]
    )
    with tab_catering:
        for vendor_id in vendor_threads:
            render_thread(
                demo, vendor_id, vendor_name(vendor_id), by_thread[vendor_id], animate
            )
    with tab_sponsorship:
        for cafe_id in cafe_threads:
            render_thread(
                demo,
                cafe_id,
                demo["cafe_names"].get(cafe_id, cafe_id),
                by_thread[cafe_id],
                animate,
            )
    demo["played"] = True


def render_thread(demo, thread_id, name, events, animate):
    with st.container(border=True):
        st.markdown(f"**{escape(name)}**")
        st.caption(f"{len(events)} messages")
        if animate and not demo["played"] and len(events) > 1:
            slot = st.empty()
            shown = []
            for event in events:
                shown.append(event)
                slot.markdown(render_bubbles(shown, name), unsafe_allow_html=True)
                time.sleep(0.28)
        else:
            st.markdown(render_bubbles(events, name), unsafe_allow_html=True)

        notes = thread_notes(demo["log"], thread_id)
        if notes:
            chips = "".join(
                f'<span class="chip note">{escape(note)}</span>' for note in notes
            )
            st.markdown(f'<div class="chips notes">{chips}</div>', unsafe_allow_html=True)


def render_decision(demo, board):
    pending = board.get("pending")
    if pending:
        catering = pending.get("catering") or []
        sponsors = pending.get("sponsorship") or []
        cheapest = catering[0] if catering else None
        held = [s for s in sponsors if s.get("status") == "needs_approval"]
        confirmed = [s for s in sponsors if s.get("status") == "confirmed"]
        people = demo["event"]["people"]
        total = cheapest["price_per_head"] * people if cheapest else 0
        advance_pct = (cheapest.get("advance_pct") or 0) if cheapest else 0
        advance = total * advance_pct // 100

        st.markdown(
            f"""
            <div class="decision-card">
              <div class="decision-kicker">ONE DECISION · THE WORKFLOW IS PAUSED</div>
              <div class="decision-title">Approve the plan?</div>
              <div class="decision-text">
                The agent has compared the offers. Nothing is booked until you decide.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        columns = st.columns(3)
        if cheapest:
            columns[0].metric(
                "Catering",
                vendor_name(cheapest["vendor_id"]),
                f"{rupees(total)} total",
            )
        else:
            columns[0].metric("Catering", "No clean quote", "cannot book")
        columns[1].metric(
            "Confirmed sponsorship",
            rupees(sum((s.get("committed_inr") or 0) for s in confirmed)),
            f"{len(confirmed)} cafe(s)",
        )
        columns[2].metric(
            "Held offer",
            rupees(sum((s.get("offer_inr") or 0) for s in held)),
            "needs your approval" if held else "none",
        )

        if cheapest:
            approve_line = (
                f"Book <b>{escape(vendor_name(cheapest['vendor_id']))}</b> at "
                f"{rupees(cheapest['price_per_head'])}/head: <b>{rupees(total)}</b> total, "
                f"<b>{rupees(advance)}</b> advance ({advance_pct}%), "
                f"<b>{rupees(total - advance)}</b> due later."
            )
        else:
            approve_line = "There is no clean catering quote to book."
        if held:
            approve_line += " Also confirm " + ", ".join(
                f"<b>{escape(s.get('cafe_name', s['cafe_id']))}</b>'s "
                f"{rupees(s.get('offer_inr'))} held offer."
                for s in held
            )
        reject_line = (
            "Reject: no caterer is booked. "
            + (
                "The held offer stays unconfirmed. "
                if held
                else ""
            )
            + "Confirmed sponsorship already in the ledger remains confirmed."
        )
        st.markdown(
            f"""
            <div class="consequence">
              <div><span class="yes">Approve</span> {approve_line}</div>
              <div style="margin-top:0.45rem"><span class="no">Reject</span> {reject_line}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        left, right = st.columns([1, 1])
        if left.button("Approve plan", type="primary", key="approve-plan"):
            try:
                with st.spinner("Booking the caterer and writing the documents..."):
                    decide_plan(demo, "approve")
            except Exception as error:  # noqa: BLE001
                st.error(f"Could not approve: {error}")
            else:
                st.rerun()
        if right.button("Reject plan", key="reject-plan"):
            try:
                with st.spinner("Closing the plan..."):
                    decide_plan(demo, "reject")
            except Exception as error:  # noqa: BLE001
                st.error(f"Could not reject: {error}")
            else:
                st.rerun()


def render_outcome(demo, board):
    if board.get("status") == "approved":
        st.success("Approved. The plan is booked.")
        booking = demo.get("booking")
        if demo.get("booking_error"):
            st.error(f"The plan was approved, but booking failed: {demo['booking_error']}")
        if booking:
            po = booking["po"]
            columns = st.columns(4)
            columns[0].metric("Caterer", vendor_name(booking["vendor_id"]))
            columns[1].metric("Order total", rupees(po["total"]))
            columns[2].metric("Advance", rupees(po["advance_amount"]))
            columns[3].metric("Balance due", rupees(po["balance_due"]))
            st.caption(
                f"Purchase order {po['po_number']} was written. Everything is simulated; "
                "no order, message or payment was sent."
            )
        elif not demo.get("booking_error"):
            st.warning(
                "No clean catering quote was available, so no caterer was booked."
            )
    elif board.get("status") == "rejected":
        st.warning(
            "Plan rejected. No caterer was booked; the held sponsor offer stays unconfirmed."
        )
    elif board.get("status") != "open":
        st.info(f"Status: {human_status(board.get('status'))}")

    shortlists = board.get("shortlists", {})
    sponsors = shortlists.get("sponsorship", [])
    if sponsors:
        st.markdown("**Sponsorship after the decision**")
        for sponsor in sponsors:
            name = sponsor.get("cafe_name", sponsor["cafe_id"])
            amount = sponsor.get("committed_inr") or sponsor.get("offer_inr")
            st.markdown(
                f"- **{escape(name)}** · {human_status(sponsor.get('status'))} · "
                f"{rupees(amount)}"
            )


def render_money(demo, board):
    ledger, money_in, money_out, tentative_note = money_rows(demo)
    total_in = sum(amount for _, amount in money_in)
    total_out = sum(amount for _, amount in money_out)
    st.markdown("#### Money")
    top = st.columns(3)
    top[0].metric("Money in", rupees(total_in))
    top[1].metric("Catering committed", rupees(total_out))
    top[2].metric("Available", rupees(ledger["balance"]))

    st.markdown("**Where it came from**")
    for label, amount in money_in:
        st.markdown(budget_bar(label, amount, max(total_in, 1), "#2f6db3"), unsafe_allow_html=True)
    st.markdown("**Where it went**")
    if money_out:
        for label, amount in money_out:
            st.markdown(
                budget_bar(label, amount, max(total_in, 1), "#d9822b"),
                unsafe_allow_html=True,
            )
    else:
        st.caption("Nothing committed yet.")

    catering_budget = track_budget(demo["event"], "catering")
    committed = demo["ledger"].committed("catering")
    st.markdown(
        f"**Catering track:** {rupees(committed)} committed of "
        f"{rupees(catering_budget)}"
    )
    st.progress(
        min(1.0, committed / catering_budget) if catering_budget else 0.0,
        text=f"{rupees(max(0, catering_budget - committed))} left in the catering budget",
    )
    if tentative_note:
        st.caption(tentative_note)

    # The raw ledger is useful for a reviewer, but it is not the story.
    with st.expander("Ledger entries (plain arithmetic)"):
        for entry in ledger["entries"]:
            st.markdown(
                f"- `{entry['kind']}` · `{entry['track'] or 'general'}` · "
                f"{rupees(entry['amount'])} · {escape(entry['note'])}"
            )


def render_documents(demo):
    folder = demo["dir"] / "output"
    pos = sorted(folder.glob("purchase_orders/*.md"))
    agreements = sorted(folder.glob("agreements/*.md"))
    if not pos and not agreements:
        return
    st.markdown("#### Simulated documents")
    st.caption(
        "These are plain Markdown files written to the temporary run folder. They are not "
        "legal agreements and no payment was made."
    )
    columns = st.columns(2)
    with columns[0]:
        st.markdown("**Purchase order**")
        if pos:
            for path in pos:
                st.code(path.read_text(encoding="utf-8"))
                st.download_button(
                    "Download PO",
                    data=path.read_bytes(),
                    file_name=path.name,
                    mime="text/markdown",
                    key=f"download-{path.name}",
                )
        else:
            st.caption("No purchase order yet.")
    with columns[1]:
        st.markdown("**Sponsorship agreements**")
        if agreements:
            for path in agreements:
                with st.expander(path.name):
                    st.code(path.read_text(encoding="utf-8"))
        else:
            st.caption("No agreement yet.")


def render_activity(demo):
    with st.expander("Raw activity log (for debugging)"):
        cleaned = []
        for line in demo["log"]:
            cleaned.append(line.replace(str(demo["dir"]), "run"))
        st.code("\n".join(cleaned[-120:]) or "No steps recorded.", language="text")


GUIDED_STATUS_LABELS = {
    "not started": "not started",
    "open": "working",
    "waiting": "waiting for reply",
    "waiting_first": "waiting for reply",
    "waiting_offer": "waiting for offer",
    "waiting_final": "waiting for final answer",
    "waiting_ack": "waiting for confirmation",
    "quoted": "quote received",
    "confirmed": "confirmed",
    "needs_approval": "held for you",
    "needs_review": "needs review",
    "needs_negotiation": "negotiating",
    "held": "held for you",
    "interested": "offer received",
    "declined": "declined",
    "dropped": "dropped",
}


def guided_status(status):
    return GUIDED_STATUS_LABELS.get(status, (status or "unknown").replace("_", " "))


def dispose_demo(demo):
    if demo is None:
        return
    if isinstance(demo, guided.GuidedDemo):
        demo.close()
    else:
        close_demo(demo)


def initials(name):
    parts = [part for part in str(name).replace("&", " ").split() if part]
    return "".join(part[0].upper() for part in parts[:2]) or "?"


def html_text(text):
    return escape(str(text)).replace("\n", "<br>")


def simulated_time(event):
    """A stable, readable time inside the simulated working day."""
    minutes = 9 * 60 + 30 + (int(event.get("seq", 0)) * 7) % 330
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def render_guided_intake(live_mode):
    spec = load_event(str(SPEC_PATH))
    st.markdown(
        """
        <div class="hero guided-hero">
          <div class="hero-kicker">SIMULATED AGENT WORKSPACE</div>
          <div class="hero-title">Give the agent a brief. Watch it work the phones.</div>
          <div class="hero-text">
            The agent searches a cafe directory, ranks the best fits, messages caterers and
            cafes, waits for replies, writes follow-ups, compares offers, and stops once for
            your decision. The clock is simulated, so you can step through the whole run.
          </div>
          <div class="hero-badges">
            <span>Real waiting workflow</span>
            <span>Multi-turn replies</span>
            <span>No real messages or payments</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        render_step(1, "Your brief", "active")
        + render_step(2, "Agent works", "idle")
        + render_step(3, "Offers compared", "idle")
        + render_step(4, "You decide", "idle"),
        unsafe_allow_html=True,
    )

    with st.form("guided-event-plan"):
        st.markdown("#### Your event")
        left, right = st.columns(2)
        with left:
            name = st.text_input("Event name", value=spec["name"])
            event_date = st.date_input("Date", value=dt.date.fromisoformat(spec["date"]))
            people = st.number_input(
                "Guests", min_value=1, max_value=5000, value=int(spec["people"]), step=5
            )
            area = st.selectbox("Area", AREAS, index=AREAS.index(spec.get("area", "north")))
        with right:
            budget = st.number_input(
                "Total budget (Rs)",
                min_value=1000,
                max_value=10_000_000,
                value=int(spec["budget_inr"]),
                step=1000,
            )
            target = st.number_input(
                "Sponsorship goal (Rs)",
                min_value=100,
                max_value=10_000_000,
                value=int(spec["sponsorship_target_inr"]),
                step=500,
            )
            floor = st.number_input(
                "Minimum offer you would accept (Rs)",
                min_value=100,
                max_value=10_000_000,
                value=int(spec["sponsorship_min_inr"]),
                step=500,
            )
            share = st.slider(
                "Catering share of the total budget (%)",
                min_value=30,
                max_value=70,
                value=int(round(spec["budget_shares"]["catering"] * 100)),
                step=5,
            )
        st.caption(
            "The budget splits into catering, decor & goodies, and a 15% reserve. "
            "Every quote, rule and ledger entry is calculated from these numbers."
        )
        submitted = st.form_submit_button("Start the simulation", type="primary")

    if submitted:
        event, errors = make_event(
            spec,
            name=name,
            event_date=event_date,
            people=people,
            budget=budget,
            target=target,
            floor=floor,
            area=area,
            share_pct=share,
        )
        if errors:
            for error in errors:
                st.error(error)
            return
        demo = None
        try:
            with st.spinner("Ranking cafes and sending the first messages..."):
                demo = guided.build_guided_demo(event, live=live_mode)
        except Exception as error:  # noqa: BLE001 - show the failure instead of a traceback
            if demo is not None:
                demo.close()
            st.error(f"Could not start the simulation: {error}")
        else:
            st.session_state.demo = demo
            st.rerun()


def guided_stage_state(demo, key):
    stage = demo.stage
    if key in {"brief", "search", "outreach"}:
        return "done"
    if key == "waiting":
        return "active" if stage == "waiting" else "done"
    if key == "offers":
        if stage == "waiting":
            return "active" if demo.day >= 1 else "idle"
        return "done" if stage in {"decision", "done"} else "idle"
    if key == "decision":
        if stage == "decision":
            return "active"
        if demo.status == "approved":
            return "done"
        if demo.status == "rejected":
            return "bad"
        return "idle"
    if key == "booked":
        return "done" if demo.status == "approved" else ("bad" if demo.status == "rejected" else "idle")
    return "idle"


def render_guided_rail(demo):
    stages = [
        ("brief", "Brief"),
        ("search", "Discovery"),
        ("outreach", "Outreach"),
        ("waiting", "Waiting"),
        ("offers", "Offers"),
        ("decision", "Decision"),
        ("booked", "Booked"),
    ]
    parts = []
    for index, (key, label) in enumerate(stages, 1):
        state = guided_stage_state(demo, key)
        mark = {"done": "OK", "active": str(index), "bad": "!", "idle": str(index)}[state]
        parts.append(
            f'<div class="rail-step {state}"><div class="rail-dot">{mark}</div>'
            f'<div class="rail-label">{escape(label)}</div></div>'
        )
        if index < len(stages):
            line = "done" if state == "done" else "idle"
            parts.append(f'<div class="rail-line {line}"></div>')
    st.markdown('<div class="rail">' + "".join(parts) + "</div>", unsafe_allow_html=True)


def render_guided_header(demo):
    if demo.status == "approved":
        state, label = "done", "Approved and booked"
    elif demo.status == "rejected":
        state, label = "bad", "Plan rejected"
    elif demo.stage == "decision":
        state, label = "active", "Paused for your decision"
    else:
        state, label = "active", "Agent is working"
    mode = "Live classifier (Groq)" if demo.live else "Replay (deterministic)"
    st.markdown(
        f"""
        <div class="statusline {state}">
          <span class="dot"></span><b>{escape(label)}</b>
          <span class="muted">| {escape(demo.event['name'])} | Day {demo.day} | {mode}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_guided_rail(demo)


def render_guided_summary(demo):
    event = demo.event
    columns = st.columns(6)
    columns[0].metric("Guests", f"{event['people']:,}")
    columns[1].metric("Date", event["date"])
    columns[2].metric("Total budget", rupees(event["budget_inr"]))
    columns[3].metric("Catering budget", rupees(track_budget(event, "catering")))
    columns[4].metric("Sponsorship goal", rupees(event["sponsorship_target_inr"]))
    columns[5].metric("Minimum offer", rupees(event["sponsorship_min_inr"]))
    st.caption(
        f"Area: {event['area']} | package: "
        f"{event.get('sponsorship_package', 'logo on the posters')} | "
        f"day {demo.day} of the simulated clock"
    )


def render_guided_controls(demo):
    st.markdown("#### Simulation clock")
    st.caption(
        "Each click moves the simulated day forward. Replies are queued in the mailbox and "
        "only the threads with mail due today wake up. Nothing happens in real time."
    )
    controls = st.columns([1, 1.25, 1.25, 1.4])
    controls[0].metric("Day", demo.day)
    if demo.stage == "waiting":
        if controls[1].button("Advance one day", type="primary", key="advance-day"):
            demo.advance(1)
            st.rerun()
        if controls[2].button("Skip to decision", key="skip-decision"):
            demo.advance_to_decision()
            st.rerun()
        controls[3].info(
            "Watch the waiting room. A vendor with no quote yet is parked, not finished."
        )
    elif demo.stage == "decision":
        controls[1].success("Clock paused")
        controls[2].caption("Every thread is settled. The next step is yours.")
    elif demo.status == "approved":
        controls[1].success("Booked")
        controls[2].caption("The ledger and documents are updated below.")
    elif demo.status == "rejected":
        controls[1].warning("Rejected")
        controls[2].caption("No caterer was booked.")
    else:
        controls[1].caption("The run is complete.")


def render_guided_waiting_room(demo):
    rows = demo.vendor_rows() + demo.cafe_rows()
    waiting = [row for row in rows if row.get("waiting")]
    st.markdown("#### Waiting room")
    st.caption(
        f"Day {demo.day}. The mailbox holds replies for future days. "
        f"{len(waiting)} thread(s) are parked right now."
    )
    for row in rows:
        status = row.get("status")
        readable = guided_status(status)
        if row.get("waiting"):
            due = row.get("due")
            detail = f"reply due day {due}" if due is not None else "waiting for a reply"
            state = "waiting"
            icon = "..."
        elif status in {"quoted", "confirmed"}:
            detail = "done"
            state = "done"
            icon = "OK"
        elif status in {"needs_approval", "held"}:
            detail = "held for your decision"
            state = "held"
            icon = "!"
        else:
            detail = readable
            state = "idle"
            icon = "-"
        track = "Cafe" if row["track"] == "sponsorship" else "Caterer"
        unread = demo.unread(row["thread_id"])
        badge = f'<span class="chat-badge">{unread} new</span>' if unread else ""
        st.markdown(
            f"""
            <div class="waiting-row {state}">
              <div class="waiting-avatar">{escape(initials(row['name']))}</div>
              <div class="waiting-copy">
                <div class="waiting-name">{escape(row['name'])} {badge}</div>
                <div class="waiting-meta">{track} | {escape(readable)}</div>
              </div>
              <div class="waiting-due">{escape(detail)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_guided_activity(demo):
    st.markdown("#### Agent activity")
    st.caption("The real steps the agent took, in the order the run produced them.")
    shown = demo.actions[-9:]
    for action in reversed(shown):
        st.markdown(
            f"""
            <div class="feed-item">
              <div class="feed-day">Day {action['day']}</div>
              <div class="feed-text">{html_text(action['text'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_guided_bubbles(events, name):
    parts = []
    for event in events:
        side = "agent" if event["role"] == "agent" else "vendor"
        who = "Event agent" if side == "agent" else name
        kind = KIND_LABELS.get(event.get("kind", ""), "")
        if side == "agent" and kind:
            who = f"{who} | {kind}"
        note = (
            f'<div class="bubble-note">{escape(event["note"])}</div>'
            if event.get("note")
            else ""
        )
        parts.append(
            f'<div class="chat {side}"><div class="bubble-wrap">'
            f'<div class="who">{escape(who)} '
            f'<span class="day-tag">Day {event["day"]} | {simulated_time(event)}</span></div>'
            f'<div class="bubble">{html_text(event["body"])}</div>{note}'
            f"</div></div>"
        )
    return '<div class="chatwrap">' + "".join(parts) + "</div>"


def guided_thread_notes(demo, thread_id):
    if thread_id.startswith("cafe_"):
        # Cafe classification notes already sit under the matching bubble.
        return []
    return thread_notes(demo.thread_logs.get(thread_id, []), thread_id)


def render_guided_thread(demo, row):
    thread_id = row["thread_id"]
    events = demo.transcript.for_thread(thread_id, up_to_day=demo.day)
    if not events:
        return
    with st.container(border=True):
        unread = demo.unread(thread_id)
        badge = f'<span class="chat-badge">{unread} new today</span>' if unread else ""
        st.markdown(
            f"""
            <div class="thread-head">
              <div class="thread-avatar">{escape(initials(row['name']))}</div>
              <div>
                <div class="thread-name">{escape(row['name'])} {badge}</div>
                <div class="thread-meta">{escape(guided_status(row.get('status')))}</div>
              </div>
              <div class="thread-day">Day {demo.day}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(render_guided_bubbles(events, row["name"]), unsafe_allow_html=True)
        if row.get("waiting"):
            due = row.get("due")
            due_text = f"reply due day {due}" if due is not None else "waiting for a reply"
            st.markdown(
                f"""
                <div class="typing-row"><span class="typing-dot"></span>
                <span>{escape(row['name'])} is quiet. {escape(due_text)}.</span></div>
                """,
                unsafe_allow_html=True,
            )
        notes = guided_thread_notes(demo, thread_id)
        if notes:
            chips = "".join(
                f'<span class="chip note">{escape(note)}</span>' for note in notes[-6:]
            )
            st.markdown(f'<div class="chips notes">{chips}</div>', unsafe_allow_html=True)


def render_guided_conversations(demo):
    st.markdown("#### The conversations")
    st.caption(
        "These are the simulated messages that have happened by the current day. "
        "Blue bubbles are the agent; white bubbles are the vendor or cafe. "
        "The chips are what the classifier and the rules understood. "
        "Open the Sponsorship tab to watch the cafe threads."
    )
    vendor_rows = demo.vendor_rows()
    cafe_rows = demo.cafe_rows()
    tab_catering, tab_sponsorship = st.tabs(
        [f"Catering | {len(vendor_rows)} threads", f"Sponsorship | {len(cafe_rows)} threads"]
    )
    with tab_catering:
        for row in vendor_rows:
            render_guided_thread(demo, row)
    with tab_sponsorship:
        for row in cafe_rows:
            render_guided_thread(demo, row)


def render_guided_decision(demo):
    board = demo.board()
    pending = board.get("pending")
    if not pending:
        return
    catering = pending.get("catering") or []
    sponsors = pending.get("sponsorship") or []
    cheapest = catering[0] if catering else None
    held = [sponsor for sponsor in sponsors if sponsor.get("status") == "needs_approval"]
    confirmed = [sponsor for sponsor in sponsors if sponsor.get("status") == "confirmed"]
    people = demo.event["people"]
    total = cheapest["price_per_head"] * people if cheapest else 0
    advance_pct = (cheapest.get("advance_pct") or 0) if cheapest else 0
    advance = total * advance_pct // 100

    st.markdown(
        f"""
        <div class="decision-card">
          <div class="decision-kicker">DAY {demo.day} | ONE DECISION | WORKFLOW PAUSED</div>
          <div class="decision-title">Approve the plan?</div>
          <div class="decision-text">
            The agent has finished every thread. Nothing is booked until you decide here.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    columns = st.columns(3)
    if cheapest:
        columns[0].metric(
            "Catering", guided.VENDOR_NAMES.get(cheapest["vendor_id"], cheapest["vendor_id"]),
            f"{rupees(total)} total",
        )
    else:
        columns[0].metric("Catering", "No clean quote", "cannot book")
    columns[1].metric(
        "Confirmed sponsorship",
        rupees(sum((sponsor.get("committed_inr") or 0) for sponsor in confirmed)),
        f"{len(confirmed)} cafe(s)",
    )
    columns[2].metric(
        "Held offer",
        rupees(sum((sponsor.get("offer_inr") or 0) for sponsor in held)),
        "needs your approval" if held else "none",
    )

    if cheapest:
        approve_line = (
            f"Book <b>{escape(guided.VENDOR_NAMES.get(cheapest['vendor_id'], cheapest['vendor_id']))}</b> "
            f"at {rupees(cheapest['price_per_head'])}/head: <b>{rupees(total)}</b> total, "
            f"<b>{rupees(advance)}</b> advance ({advance_pct}%), "
            f"<b>{rupees(total - advance)}</b> due later."
        )
    else:
        approve_line = "There is no clean catering quote to book."
    if held:
        approve_line += " Also confirm " + ", ".join(
            f"<b>{escape(sponsor.get('cafe_name', sponsor['cafe_id']))}</b>'s "
            f"{rupees(sponsor.get('offer_inr'))} held offer."
            for sponsor in held
        )
    reject_line = (
        "Reject: no caterer is booked. "
        + ("The held offer stays unconfirmed. " if held else "")
        + "Confirmed sponsorship already in the ledger remains confirmed."
    )
    st.markdown(
        f"""
        <div class="consequence">
          <div><span class="yes">Approve</span> {approve_line}</div>
          <div style="margin-top:0.45rem"><span class="no">Reject</span> {reject_line}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    left, right = st.columns([1, 1])
    if left.button("Approve plan", type="primary", key="guided-approve"):
        try:
            with st.spinner("Booking the caterer and writing the documents..."):
                demo.decide("approve")
        except Exception as error:  # noqa: BLE001
            st.error(f"Could not approve: {error}")
        else:
            st.rerun()
    if right.button("Reject plan", key="guided-reject"):
        try:
            with st.spinner("Closing the plan..."):
                demo.decide("reject")
        except Exception as error:  # noqa: BLE001
            st.error(f"Could not reject: {error}")
        else:
            st.rerun()


def render_guided_outcome(demo):
    if demo.status == "approved":
        st.success("Approved. The plan is booked.")
        booking = demo.booking
        if demo.booking_error:
            st.error(f"The plan was approved, but booking failed: {demo.booking_error}")
        if booking:
            po = booking["po"]
            columns = st.columns(4)
            columns[0].metric(
                "Caterer", guided.VENDOR_NAMES.get(booking["vendor_id"], booking["vendor_id"])
            )
            columns[1].metric("Order total", rupees(po["total"]))
            columns[2].metric("Advance", rupees(po["advance_amount"]))
            columns[3].metric("Balance due", rupees(po["balance_due"]))
            st.caption(
                f"Purchase order {po['po_number']} was written. Everything is simulated; "
                "no order, message or payment was sent."
            )
        elif not demo.booking_error:
            st.warning("No clean catering quote was available, so no caterer was booked.")
    elif demo.status == "rejected":
        st.warning(
            "Plan rejected. No caterer was booked; the held sponsor offer stays unconfirmed."
        )
    else:
        return

    board = demo.board()
    sponsors = board.get("shortlists", {}).get("sponsorship", [])
    if sponsors:
        st.markdown("**Sponsorship after the decision**")
        for sponsor in sponsors:
            name = sponsor.get("cafe_name", sponsor["cafe_id"])
            amount = sponsor.get("committed_inr") or sponsor.get("offer_inr")
            st.markdown(
                f"- **{escape(name)}** | {guided_status(sponsor.get('status'))} | "
                f"{rupees(amount)}"
            )


def render_guided_ranking(demo):
    board = demo.board()
    sponsor_by_id = {
        sponsor["cafe_id"]: sponsor
        for sponsor in board.get("shortlists", {}).get("sponsorship", [])
    }
    approached = {cafe["cafe_id"] for cafe in demo.cafes}

    st.markdown("#### How the cafes were ranked")
    st.caption(
        f"Scored all {demo.directory_count} cafes in the directory on shared interests, "
        "area, past sponsorship, budget fit and footfall. A cafe whose range cannot reach "
        "your goal sorts after every cafe that can."
    )
    columns = st.columns(2)
    for position, cafe in enumerate(demo.ranking, 1):
        sponsor = sponsor_by_id.get(cafe["cafe_id"], {})
        chips = []
        if cafe["cafe_id"] in approached:
            chips.append('<span class="chip blue">approached</span>')
        else:
            chips.append('<span class="chip grey">not approached</span>')
        if sponsor.get("status"):
            chips.append(f'<span class="chip">{escape(guided_status(sponsor["status"]))}</span>')
        if not cafe["reaches_target"]:
            chips.append('<span class="chip amber">under target range</span>')
        components = cafe["components"]
        bars = []
        for label, value, maximum in [
            ("interests", components["interest"], 12),
            ("area", components["area"], 6),
            ("past sponsor", components["past_sponsor"], 5),
            ("budget fit", components["budget"], 8),
            ("footfall", components["reach"], 10),
        ]:
            percent = round(100 * value / maximum) if maximum else 0
            bars.append(
                f'<div class="comp-row"><span>{label}</span>'
                f'<div class="mini"><div style="width:{percent}%"></div></div>'
                f"<span>{value}</span></div>"
            )
        low, high = cafe["budget_range"]
        with columns[(position - 1) % 2]:
            st.markdown(
                f"""
                <div class="card rank-card">
                  <div class="rank-head">
                    <span class="rank-no">{position}</span>
                    <span class="rank-name">{escape(cafe['name'])}</span>
                    <span class="score">{cafe['score']} pts</span>
                  </div>
                  <div class="muted">{escape(cafe['area'])} | footfall {cafe['footfall']:,}
                    | range {rupees(low)}-{rupees(high)}</div>
                  <div class="chips">{''.join(chips)}</div>
                  {''.join(bars)}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Caterers contacted")
    vendor_columns = st.columns(3)
    for column, row in zip(vendor_columns, demo.vendor_rows()):
        price = row.get("price_per_head")
        detail = f"{rupees(price)}/head" if price else "waiting for a quote"
        if row.get("advance_pct") is not None and price:
            detail += f" | {row['advance_pct']}% advance"
        column.markdown(
            f"""
            <div class="card small-card">
              <b>{escape(row['name'])}</b>
              <div class="muted">{detail}</div>
              <div class="chip">{escape(guided_status(row.get('status')))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_guided_money(demo):
    ledger = ledger_board(demo.ledger, demo.event)
    entries = ledger["entries"]
    confirmed = {
        entry["note"] for entry in entries if entry["kind"] == "sponsorship_confirmed"
    }
    money_in = [
        (
            "Starting budget",
            ledger["balance"] - ledger["sponsorship_income"] + ledger["committed"],
        )
    ]
    for entry in entries:
        if entry["kind"] == "sponsorship_confirmed":
            name = demo.cafe_names.get(entry["note"], entry["note"])
            money_in.append((f"Sponsorship | {name}", entry["amount"]))
    money_out = []
    for entry in entries:
        if entry["kind"] == "commitment":
            name = guided.VENDOR_NAMES.get(entry["note"], entry["note"])
            money_out.append((f"Catering | {name}", entry["amount"]))

    total_in = sum(amount for _, amount in money_in)
    total_out = sum(amount for _, amount in money_out)
    st.markdown("#### Money")
    top = st.columns(3)
    top[0].metric("Money in", rupees(total_in))
    top[1].metric("Catering committed", rupees(total_out))
    top[2].metric("Available", rupees(ledger["balance"]))

    st.markdown("**Where it came from**")
    for label, amount in money_in:
        st.markdown(
            budget_bar(label, amount, max(total_in, 1), "#2f6db3"), unsafe_allow_html=True
        )
    st.markdown("**Where it went**")
    if money_out:
        for label, amount in money_out:
            st.markdown(
                budget_bar(label, amount, max(total_in, 1), "#d9822b"),
                unsafe_allow_html=True,
            )
    else:
        st.caption("Nothing committed yet.")

    catering_budget = track_budget(demo.event, "catering")
    committed = demo.ledger.committed("catering")
    st.markdown(
        f"**Catering track:** {rupees(committed)} committed of {rupees(catering_budget)}"
    )
    st.progress(
        min(1.0, committed / catering_budget) if catering_budget else 0.0,
        text=f"{rupees(max(0, catering_budget - committed))} left in the catering budget",
    )
    if ledger["tentative"]:
        if any(
            entry["kind"] == "sponsorship_tentative" and entry["note"] in confirmed
            for entry in entries
        ):
            st.caption(
                f"{rupees(ledger['tentative'])} was tentative earlier. It is counted only "
                "once, after your approval turned it into confirmed income."
            )
        else:
            st.caption(
                f"{rupees(ledger['tentative'])} is a tentative promise. It is tracked but "
                "never spendable."
            )

    with st.expander("Ledger entries (plain arithmetic)"):
        for entry in entries:
            st.markdown(
                f"- `{entry['kind']}` | `{entry['track'] or 'general'}` | "
                f"{rupees(entry['amount'])} | {escape(entry['note'])}"
            )


def render_guided_documents(demo):
    folder = demo.output_dir
    pos = sorted(folder.glob("purchase_orders/*.md"))
    agreements = sorted(folder.glob("agreements/*.md"))
    if not pos and not agreements:
        return
    st.markdown("#### Simulated documents")
    st.caption(
        "Plain Markdown files written to this run's temporary folder. They are not legal "
        "agreements and no payment was made."
    )
    columns = st.columns(2)
    with columns[0]:
        st.markdown("**Purchase order**")
        if pos:
            for path in pos:
                st.code(path.read_text(encoding="utf-8"))
                st.download_button(
                    "Download PO",
                    data=path.read_bytes(),
                    file_name=path.name,
                    mime="text/markdown",
                    key=f"guided-download-{path.name}",
                )
        else:
            st.caption("No purchase order yet.")
    with columns[1]:
        st.markdown("**Sponsorship agreements**")
        if agreements:
            for path in agreements:
                with st.expander(path.name):
                    st.code(path.read_text(encoding="utf-8"))
        else:
            st.caption("No agreement yet.")


def render_guided_raw(demo):
    with st.expander("Raw activity log (for debugging)"):
        lines = [f"day {action['day']}: {action['text']}" for action in demo.actions]
        st.code("\n".join(lines[-140:]) or "No steps recorded.", language="text")


def render_guided_page(demo):
    board = demo.board()
    render_guided_header(demo)
    render_guided_summary(demo)
    render_guided_controls(demo)
    if board.get("pending"):
        render_guided_decision(demo)
    else:
        render_guided_outcome(demo)

    left, right = st.columns([1.7, 1])
    with left:
        render_guided_conversations(demo)
    with right:
        render_guided_waiting_room(demo)
        render_guided_activity(demo)

    render_guided_ranking(demo)
    render_guided_money(demo)
    render_guided_documents(demo)
    render_guided_raw(demo)
    st.divider()
    if demo.stage == "done" and st.button("Plan another event", key="guided-restart-bottom"):
        dispose_demo(demo)
        st.session_state.demo = None
        st.rerun()


def show():
    st.set_page_config(
        page_title="Event-ops agent",
        page_icon="🎪",
        layout="wide",
    )
    inject_css()
    st.markdown(
        '<div class="brand">EVENT-OPS AGENT <span>· simulated end to end</span></div>',
        unsafe_allow_html=True,
    )

    if "demo" not in st.session_state:
        st.session_state.demo = None
    if "ws_agent" not in st.session_state:
        st.session_state.ws_agent = None

    has_key = has_groq_key()
    with st.sidebar:
        st.markdown("## Settings")
        experience = st.radio(
            "Experience",
            ["Guided demo", "Agent workspace"],
            index=0,
            help=(
                "Guided demo is the day-by-day walkthrough. Agent workspace is the V2 "
                "operator chat with contacts, activity, plans, finance and meetings."
            ),
        )
        live_mode = st.toggle(
            "Live mode (Groq)",
            value=bool(has_key and os.getenv("UI_LIVE") == "1"),
            disabled=not has_key,
            help=(
                "Classify replies and extract quotes with Groq. Vendor and cafe messages are "
                "still simulated. Needs GROQ_API_KEY."
            ),
        )
        if not has_key:
            st.caption("Live mode is off: add `GROQ_API_KEY` to Streamlit secrets.")
        st.caption("Mode changes apply when you start a new plan.")
        with st.expander("How to enable Live mode"):
            st.markdown(
                """
                1. Create a key at <https://console.groq.com>.
                2. In Streamlit Cloud open **Manage app → Settings → Secrets**.
                3. Add:

                ```toml
                GROQ_API_KEY = "gsk_..."
                # optional: make Live the default
                UI_LIVE = "1"
                ```

                4. Save and reboot the app. The switch above becomes active.

                Live mode changes only classification and extraction. The vendors and cafes
                are still scripted, and no real message is sent.
                """
            )
        st.divider()
        if experience == "Agent workspace":
            st.markdown("**Workspace controls**")
            st.caption(
                "The workspace keeps one persistent operator. Use the chat, or open the "
                "contact, activity, plan, finance and meeting views."
            )
            if st.session_state.ws_agent is not None and st.button("Close workspace"):
                workspace_ui.reset_workspace()
                st.rerun()
        else:
            st.markdown("**Demo controls**")
            st.caption(
                "Advance one simulated day at a time. The waiting room shows which replies "
                "are due and which threads are parked."
            )
            if st.session_state.demo is not None and st.button("Start over"):
                dispose_demo(st.session_state.demo)
                st.session_state.demo = None
                st.rerun()
        st.divider()
        st.caption("EVENT-OPS · simulated end to end")

    if experience == "Agent workspace":
        workspace_ui.render(live_mode)
        return

    if st.session_state.demo is None:
        render_guided_intake(live_mode)
        return

    demo = st.session_state.demo
    if isinstance(demo, guided.GuidedDemo):
        render_guided_page(demo)
    else:
        # Compatibility with an old session from before the guided demo existed.
        dispose_demo(demo)
        st.session_state.demo = None
        st.rerun()


def inject_css():
    st.markdown(
        """
        <style>
        .block-container {max-width: 1180px; padding-top: 2.2rem;}
        .brand {font-size: 0.76rem; letter-spacing: 0.16em; font-weight: 800;
          color: #2f6db3; margin-bottom: 10px;}
        .brand span {letter-spacing: 0.04em; color: #8393a8; font-weight: 600;}
        .hero {
          background: linear-gradient(120deg, #eaf2ff 0%, #f7fbff 58%, #eef8f2 100%);
          border: 1px solid #d9e5f5; border-radius: 20px; padding: 26px 28px;
          margin-bottom: 18px;
        }
        .hero-kicker {font-size: 0.72rem; letter-spacing: 0.14em; color: #2f6db3;
          font-weight: 700; margin-bottom: 8px;}
        .hero-title {font-size: 2rem; line-height: 1.15; font-weight: 750; color: #142033;
          margin-bottom: 8px;}
        .hero-text {color: #42536a; max-width: 820px; font-size: 1.02rem;}
        .statusline {display: flex; align-items: center; gap: 8px; padding: 12px 16px;
          border-radius: 12px; border: 1px solid #d9e5f5; background: #f7fbff;
          margin-bottom: 16px;}
        .statusline .dot {width: 10px; height: 10px; border-radius: 99px; background: #2f6db3;}
        .statusline.active {background: #fff9e8; border-color: #f0d48a;}
        .statusline.active .dot {background: #d99a00;}
        .statusline.done {background: #edf8f1; border-color: #bfe3cc;}
        .statusline.done .dot {background: #2e8b57;}
        .statusline.bad {background: #fdf0f0; border-color: #efc3c3;}
        .statusline.bad .dot {background: #c0392b;}
        .muted {color: #6b7a90; font-size: 0.88rem;}
        .decision-card {background: #12233b; color: #f5f9ff; border-radius: 18px;
          padding: 22px 24px; margin: 14px 0 16px;}
        .decision-kicker {font-size: 0.7rem; letter-spacing: 0.14em; color: #9fc2f0;
          font-weight: 700; margin-bottom: 6px;}
        .decision-title {font-size: 1.55rem; font-weight: 750; margin-bottom: 6px;}
        .decision-text {color: #c7d6ea; max-width: 800px;}
        .consequence {background: #f7fbff; border: 1px solid #d9e5f5; border-radius: 12px;
          padding: 14px 16px; margin: 8px 0 12px; color: #2b3b50;}
        .consequence .yes {color: #2e8b57; font-weight: 750; margin-right: 4px;}
        .consequence .no {color: #c0392b; font-weight: 750; margin-right: 4px;}
        .step {display: inline-flex; align-items: center; gap: 9px; padding: 8px 12px;
          border-radius: 12px; margin: 0 8px 10px 0; background: #f4f7fb;
          border: 1px solid #e2e9f3; min-width: 150px;}
        .step-mark {width: 22px; height: 22px; border-radius: 99px; display: grid;
          place-items: center; font-size: 0.8rem; font-weight: 800; background: #e8eef7;
          color: #5a6b82;}
        .step.done .step-mark {background: #dff2e6; color: #2e8b57;}
        .step.active {background: #fff9e8; border-color: #f0d48a;}
        .step.active .step-mark {background: #d99a00; color: white;}
        .step.bad .step-mark {background: #fde8e8; color: #c0392b;}
        .step-no {font-size: 0.66rem; letter-spacing: 0.08em; color: #7d8da3;
          text-transform: uppercase;}
        .step-label {font-weight: 650; color: #1b2430; font-size: 0.92rem;}
        .card {background: #ffffff; border: 1px solid #e2e9f3; border-radius: 14px;
          padding: 14px 16px; margin-bottom: 12px; box-shadow: 0 1px 2px rgba(20,32,51,0.03);}
        .small-card {margin-bottom: 6px;}
        .rank-head {display: flex; align-items: baseline; gap: 8px; margin-bottom: 4px;}
        .rank-no {background: #12233b; color: white; border-radius: 8px; font-size: 0.72rem;
          padding: 2px 7px; font-weight: 750;}
        .rank-name {font-weight: 720; color: #1b2430; font-size: 1.02rem;}
        .score {margin-left: auto; color: #2f6db3; font-weight: 750; font-size: 0.85rem;}
        .chips {display: flex; flex-wrap: wrap; gap: 5px; margin: 7px 0 2px;}
        .chip {display: inline-block; border-radius: 99px; padding: 2px 8px;
          font-size: 0.72rem; font-weight: 620; background: #eef3f9; color: #40536c;
          border: 1px solid #dde6f1; margin: 2px 4px 2px 0;}
        .chip.blue {background: #e4efff; color: #245ca0; border-color: #c9ddfa;}
        .chip.grey {background: #f3f5f8; color: #7a8799;}
        .chip.amber {background: #fff6dd; color: #916500; border-color: #f0d48a;}
        .chip.note {background: #f7f9fc; font-weight: 520; color: #44566e;}
        .comp-row {display: grid; grid-template-columns: 88px 1fr 24px; gap: 8px;
          align-items: center; font-size: 0.72rem; color: #67788f; margin-top: 4px;}
        .mini {height: 6px; border-radius: 99px; background: #eef3f9; overflow: hidden;}
        .mini div {height: 100%; border-radius: 99px; background: #7fa9dd;}
        .chatwrap {margin: 4px 0 8px;}
        .chat {display: flex; margin: 8px 0;}
        .chat.agent {justify-content: flex-end;}
        .chat.vendor {justify-content: flex-start;}
        .bubble-wrap {max-width: 86%;}
        .chat.agent .who {text-align: right;}
        .who {font-size: 0.68rem; color: #7a8ca3; margin-bottom: 3px;}
        .bubble {padding: 9px 13px; border-radius: 14px; font-size: 0.92rem;
          line-height: 1.4; color: #1b2430; background: #eef3f9;
          border-bottom-left-radius: 4px;}
        .chat.agent .bubble {background: #2f6db3; color: #ffffff;
          border-bottom-left-radius: 14px; border-bottom-right-radius: 4px;}
        .money-row {display: grid; grid-template-columns: 220px 1fr 110px; gap: 10px;
          align-items: center; margin: 7px 0; font-size: 0.86rem;}
        .money-label {color: #40536c;}
        .money-track {height: 12px; border-radius: 99px; background: #eef3f9; overflow: hidden;}
        .money-fill {height: 100%; border-radius: 99px;}
        .money-value {text-align: right; font-variant-numeric: tabular-nums;
          font-weight: 650; color: #1b2430;}
        .guided-hero {position: relative; overflow: hidden;}
        .guided-hero:after {content: ""; position: absolute; right: -80px; top: -90px;
          width: 280px; height: 280px; border-radius: 50%;
          background: radial-gradient(circle, rgba(47,109,179,0.18), rgba(47,109,179,0));}
        .hero-badges {display: flex; flex-wrap: wrap; gap: 7px; margin-top: 14px;}
        .hero-badges span {background: #ffffff; border: 1px solid #d9e5f5; color: #35506f;
          border-radius: 99px; padding: 3px 10px; font-size: 0.72rem; font-weight: 650;}
        .rail {display: flex; align-items: flex-start; gap: 4px; margin: 6px 0 18px;
          padding: 12px 14px; background: #f7faff; border: 1px solid #e2e9f3;
          border-radius: 14px; overflow-x: auto;}
        .rail-step {display: flex; flex-direction: column; align-items: center; gap: 5px;
          min-width: 70px;}
        .rail-dot {width: 26px; height: 26px; border-radius: 99px; display: grid;
          place-items: center; background: #e8eef7; color: #718198; font-size: 0.68rem;
          font-weight: 800; border: 2px solid #dfe7f1;}
        .rail-step.done .rail-dot {background: #dff2e6; color: #21794b; border-color: #bfe3cc;}
        .rail-step.active .rail-dot {background: #d99a00; color: #ffffff; border-color: #d99a00;
          box-shadow: 0 0 0 4px rgba(217,154,0,0.14);}
        .rail-step.bad .rail-dot {background: #fde8e8; color: #c0392b; border-color: #efc3c3;}
        .rail-label {font-size: 0.67rem; color: #718198; font-weight: 650; text-align: center;}
        .rail-step.done .rail-label, .rail-step.active .rail-label {color: #1b2430;}
        .rail-line {height: 2px; flex: 1; min-width: 14px; background: #e2e9f3;
          margin-top: 13px; border-radius: 2px;}
        .rail-line.done {background: #a9d8bb;}
        .waiting-row {display: flex; align-items: center; gap: 9px; padding: 9px 10px;
          border: 1px solid #e5ebf4; border-radius: 11px; margin-bottom: 7px;
          background: #ffffff;}
        .waiting-row.waiting {background: #fffdf4; border-color: #f0e2b4;}
        .waiting-row.done {background: #f4fbf6; border-color: #cfe8d8;}
        .waiting-row.held {background: #fff7e8; border-color: #efd7a4;}
        .waiting-avatar, .thread-avatar {width: 30px; height: 30px; border-radius: 9px;
          display: grid; place-items: center; background: #dce9ff; color: #245ca0;
          font-size: 0.66rem; font-weight: 800; flex: 0 0 auto;}
        .waiting-copy {min-width: 0; flex: 1;}
        .waiting-name {font-size: 0.78rem; font-weight: 700; color: #1b2430;
          white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
        .waiting-meta {font-size: 0.67rem; color: #718198;}
        .waiting-due {font-size: 0.65rem; color: #6b7a90; text-align: right;
          max-width: 105px; line-height: 1.25;}
        .chat-badge {display: inline-block; background: #e4efff; color: #245ca0;
          border-radius: 99px; padding: 1px 6px; font-size: 0.6rem; font-weight: 750;
          margin-left: 4px; vertical-align: middle;}
        .thread-head {display: flex; align-items: center; gap: 9px; padding-bottom: 7px;
          border-bottom: 1px solid #edf1f7; margin-bottom: 8px;}
        .thread-name {font-size: 0.9rem; font-weight: 750; color: #1b2430;}
        .thread-meta {font-size: 0.68rem; color: #718198;}
        .thread-day {margin-left: auto; font-size: 0.67rem; color: #7a8ca3;
          background: #f2f6fb; border-radius: 99px; padding: 2px 8px;}
        .day-tag {font-size: 0.58rem; color: #9aa9bc; font-weight: 500;}
        .bubble-note {font-size: 0.65rem; color: #6b7a90; margin-top: 3px;
          background: #f6f9fd; border: 1px solid #e5edf7; border-radius: 7px;
          padding: 2px 6px; display: inline-block;}
        .typing-row {display: flex; align-items: center; gap: 7px; color: #8291a6;
          font-size: 0.69rem; margin: 8px 0 4px;}
        .typing-dot {width: 7px; height: 7px; border-radius: 99px; background: #d99a00;
          animation: pulse 1.4s infinite;}
        @keyframes pulse {0%,100% {opacity: 0.35; transform: scale(0.85);}
          50% {opacity: 1; transform: scale(1.15);}}
        .feed-item {display: grid; grid-template-columns: 48px 1fr; gap: 8px;
          padding: 7px 0; border-bottom: 1px dashed #e7edf5;}
        .feed-day {font-size: 0.62rem; color: #2f6db3; font-weight: 750; padding-top: 2px;}
        .feed-text {font-size: 0.73rem; color: #40536c; line-height: 1.35;}
        @media (max-width: 760px) {
          .money-row {grid-template-columns: 120px 1fr 80px;}
          .hero-title {font-size: 1.5rem;}
          .rail-line {display: none;}
          .rail-step {min-width: 62px;}
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    show()
