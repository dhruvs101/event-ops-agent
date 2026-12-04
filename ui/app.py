"""F12: the Streamlit page. Run from the project root:

    streamlit run ui/app.py

Replay mode is the default: scripted vendors, a keyword classifier, no key, no network.
Set UI_LIVE=1 to let the classifier and extractor call Groq. The page never sends a real
message and never signs a real agreement; every document says SIMULATED.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.cafes import load_cafes
from src.dashboard import catering_rows, ledger_board, rupees, sponsor_rows, supervisor_board
from src.discovery import rank_cafes
from src.event_spec import load_event
from src.graph import build_graph
from src.ledger import Ledger
from src.offline_client import offline_client
from src.persistence import open_checkpointer
from src.runner import decide, thread_config
from src.streaming import stream_updates
from src.supervisor import build_supervisor_graph, new_supervisor_state

ROOT = Path(__file__).resolve().parents[1]
LIVE = os.getenv("UI_LIVE") == "1"


class ReplayCafes:
    """Two scripted sponsorship threads. The amount is chosen so one needs no approval."""

    def __init__(self):
        self.sent = []

    def send(self, cafe_id, kind, body):
        self.sent.append((cafe_id, kind, body))

    def reply(self, cafe_id, conversation):
        if cafe_id == "cafe_01":
            return "We can sponsor Rs 15000."
        return "We can sponsor Rs 5000."


class ReplayVendors:
    def __init__(self):
        self.sent = []

    def send(self, vendor_id, kind, body):
        self.sent.append((vendor_id, kind, body))

    def reply(self, vendor_id, conversation):
        return "Rs 260 per head."


def build_demo():
    """A complete two-track event on a fresh temporary database."""
    tmp = Path(tempfile.mkdtemp(prefix="ui-event-"))
    db = str(tmp / "event.db")
    event = load_event(str(ROOT / "spec" / "event.json"))
    cafes = rank_cafes(event, load_cafes(str(ROOT / "data" / "cafes.json")), limit=2)
    ledger = Ledger(db)
    ledger.ensure_funds(event)
    saver = open_checkpointer(db)
    client = None if LIVE else offline_client()
    vendor_graph = build_graph(
        client=client,
        vendor=ReplayVendors(),
        event=event,
        track="catering",
    )
    graph = build_supervisor_graph(
        event=event,
        event_name=event["name"],
        vendor_graph=vendor_graph,
        cafes=cafes,
        cafe_service=ReplayCafes(),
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
    state = new_supervisor_state(
        event, event["name"], ["cat_01", "cat_02"], cafes
    )
    config = thread_config(event["name"], "event")
    return {
        "graph": graph,
        "ledger": ledger,
        "saver": saver,
        "config": config,
        "state": state,
        "event": event,
        "cafes": cafes,
        "dir": tmp,
        "log": [],
    }


def close_demo(demo):
    demo["saver"].conn.close()
    demo["ledger"].close()
    shutil.rmtree(demo["dir"], ignore_errors=True)


def run_event(demo):
    lines = demo["log"]
    for node, update in stream_updates(demo["graph"], demo["state"], demo["config"]):
        for entry in (update or {}).get("log") or []:
            lines.append(f"{node}: {entry}")


def show():
    st.set_page_config(page_title="Event-ops agent", layout="wide")
    st.title("Event-ops agent")
    st.caption(
        "SIMULATED: no real messages, payments or agreements. "
        + ("LIVE mode: Groq classifier/extractor." if LIVE else "Replay mode: no key needed.")
    )

    if "demo" not in st.session_state:
        st.session_state.demo = None
    demo = st.session_state.demo

    left, right = st.columns([1, 2])
    with left:
        if st.button("Run event", type="primary", disabled=demo is not None):
            st.session_state.demo = build_demo()
            demo = st.session_state.demo
            with st.spinner("Running both tracks..."):
                run_event(demo)
            st.rerun()
        if st.button("Reset", disabled=demo is None):
            close_demo(demo)
            st.session_state.demo = None
            st.rerun()

    if demo is None:
        st.info("Run the event to see the catering and sponsorship tracks.")
        return

    board = supervisor_board(demo["graph"], demo["config"])
    pending = board["pending"]

    st.subheader("Operator")
    if pending:
        st.warning(
            f"Waiting for one decision: {pending['kind']} "
            f"({', '.join(pending['options'])})"
        )
        cols = st.columns(len(pending["options"]))
        for column, option in zip(cols, pending["options"]):
            if column.button(option.title(), key=f"decide-{option}"):
                decide(demo["graph"], demo["config"], {"decision": option})
                demo["log"].append(f"operator: {option}")
                st.rerun()
    else:
        st.success(f"Status: {board['status']}")

    st.subheader("Tracks")
    tab_catering, tab_sponsorship, tab_ledger, tab_log = st.tabs(
        ["Catering", "Sponsorship", "Ledger", "Log"]
    )
    with tab_catering:
        st.dataframe(catering_rows(board["results"]), hide_index=True)
        st.write("Shortlist")
        st.dataframe(board["shortlists"].get("catering", []), hide_index=True)
    with tab_sponsorship:
        st.dataframe(sponsor_rows(board["results"]), hide_index=True)
    with tab_ledger:
        ledger = ledger_board(demo["ledger"], demo["event"])
        st.metric("Confirmed balance", rupees(ledger["balance"]))
        st.metric("Sponsorship income", rupees(ledger["sponsorship_income"]))
        st.metric("Tentative (not spendable)", rupees(ledger["tentative"]))
        st.dataframe(ledger["entries"], hide_index=True)
    with tab_log:
        st.code("\n".join(demo["log"][-80:]) or "No steps yet.", language="text")


if __name__ == "__main__":
    show()
