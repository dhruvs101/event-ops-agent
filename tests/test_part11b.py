"""Part 11b: streaming updates and the view model behind the Streamlit page."""
import json

import pytest
from langgraph.graph import END, START, StateGraph

from src.dashboard import (
    catering_rows,
    ledger_board,
    rupees,
    sponsor_rows,
    supervisor_board,
    vendor_rows,
)
from src.event_spec import load_event
from src.graph import build_graph
from src.ledger import Ledger
from src.persistence import open_checkpointer
from src.runner import run_or_resume, thread_config
from src.state import new_thread
from src.streaming import log_lines, node_names, stream_updates
from src.supervisor import build_supervisor_graph, new_supervisor_state

EVENT = load_event("spec/event.json")
CAFE = {
    "cafe_id": "cafe_01",
    "name": "Campus Brew",
    "area": "north",
    "footfall": 1200,
    "interests": ["students", "technology", "career"],
    "past_sponsor": True,
    "budget_range": [10000, 20000],
}


def labels(*names):
    return [json.dumps({"label": name, "reason": "test"}) for name in names]


class FakeCafe:
    def __init__(self, reply):
        self.reply_text = reply

    def send(self, cafe_id, kind, body):
        return None

    def reply(self, cafe_id, conversation):
        return self.reply_text


def fixed_pitch(event, cafe):
    return {"subject": "Sponsorship", "body": "A short pitch."}


def open_supervisor(tmp_path, make_client):
    ledger = Ledger(str(tmp_path / "t.db"))
    ledger.ensure_funds(EVENT)
    vendor_graph = build_graph(
        client=make_client(*labels("quote_received")),
        vendor=lambda vendor_id, kind, round_no: "Rs 260 per head.",
        event=EVENT,
        track="catering",
    )
    saver = open_checkpointer(str(tmp_path / "t.db"))
    graph = build_supervisor_graph(
        event=EVENT,
        event_name="e",
        vendor_graph=vendor_graph,
        cafes=[CAFE],
        cafe_service=FakeCafe("We can sponsor Rs 15000."),
        ledger=ledger,
        sponsor_client=make_client(*labels("interested")),
        out_dir=str(tmp_path),
        pitcher=fixed_pitch,
        checkpointer=saver,
    )
    config = thread_config("e", "event")
    state = new_supervisor_state(EVENT, "e", ["cat_01"], [CAFE])
    run_or_resume(graph, config, state)
    return graph, ledger, saver, config


def test_stream_updates_yields_each_node_and_its_log():
    builder = StateGraph(dict)
    builder.add_node("first", lambda state: {"log": ["first did work"]})
    builder.add_node("second", lambda state: {"log": ["second did work"]})
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    graph = builder.compile()

    events = list(stream_updates(graph, {"log": []}, {}))

    assert [node for node, _ in events] == ["first", "second"]
    assert list(log_lines(events)) == ["first did work", "second did work"]
    assert list(node_names(events)) == ["first", "second"]


def test_streaming_a_supervisor_stops_at_the_operator(tmp_path, make_client):
    graph, ledger, saver, config = open_supervisor(tmp_path, make_client)

    lines = list(log_lines(stream_updates(graph, {"log": []}, config)))
    board = supervisor_board(graph, config)

    assert any("supervisor:" in line for line in lines)
    assert any("catering" in line for line in lines)
    assert board["pending"]["kind"] == "event_plan"

    approved = list(stream_updates(graph, {"decision": "approve"}, config, resume=True))
    assert any(node == "approve" for node, _ in approved)
    saver.conn.close()
    ledger.close()


def test_the_rupee_format_never_uses_a_float():
    assert rupees(15000) == "Rs 15,000"
    assert rupees(0) == "Rs 0"
    assert rupees(None) == "-"


def test_vendor_rows_show_a_pending_rule_break(tmp_path, make_client):
    saver = open_checkpointer(str(tmp_path / "t.db"))
    graph = build_graph(
        client=make_client(*labels("quote_received")),
        vendor=lambda vendor_id, kind, round_no: "Rs 250 per head. We need 60% advance.",
        checkpointer=saver,
        event=EVENT,
        track="catering",
    )
    config = thread_config("e", "cat_04")
    run_or_resume(graph, config, new_thread("cat_04"))

    rows = vendor_rows(graph, "e", ["cat_04"])

    assert rows[0]["status"] == "needs_approval"
    assert rows[0]["price_per_head"] == 250
    assert rows[0]["advance_pct"] == 60
    assert rows[0]["pending"] == "rule_break"
    assert rows[0]["waiting"] is False
    saver.conn.close()


def test_supervisor_board_exposes_one_pending_decision_and_both_tracks(tmp_path, make_client):
    graph, ledger, saver, config = open_supervisor(tmp_path, make_client)

    board = supervisor_board(graph, config)

    assert board["status"] == "open"
    assert board["pending"]["kind"] == "event_plan"
    assert board["pending"]["options"] == ["approve", "reject"]
    assert {result["track"] for result in board["results"]} == {"catering", "sponsorship"}
    assert board["shortlists"]["catering"]
    assert board["shortlists"]["sponsorship"]
    performing = catering_rows(board["results"])
    assert performing[0]["vendor_id"] == "cat_01"
    assert performing[0]["price_per_head"] == 260
    saver.conn.close()
    ledger.close()


def test_sponsor_rows_put_confirmed_money_first():
    rows = sponsor_rows(
        [
            {"track": "sponsorship", "cafe_id": "cafe_02", "status": "needs_approval",
             "offer_inr": 5000, "committed_inr": 0, "flags": ["below_minimum"]},
            {"track": "sponsorship", "cafe_id": "cafe_01", "status": "confirmed",
             "offer_inr": 15000, "committed_inr": 15000, "flags": []},
            {"track": "catering", "vendor_id": "cat_01", "status": "quoted"},
        ]
    )

    assert [row["cafe_id"] for row in rows] == ["cafe_01", "cafe_02"]
    assert rows[0]["committed"] == 15000
    assert rows[1]["flags"] == "below_minimum"


def test_the_ledger_board_reports_balance_income_and_tentative(tmp_path):
    ledger = Ledger(str(tmp_path / "t.db"))
    ledger.ensure_funds(EVENT)
    ledger.confirm_sponsorship(EVENT, "cafe_01", 15000)
    ledger.promise_sponsorship(EVENT, "cafe_02", 5000)

    board = ledger_board(ledger, EVENT)

    assert board["balance"] == EVENT["budget_inr"] + 15000
    assert board["sponsorship_income"] == 15000
    assert board["tentative"] == 5000
    assert [entry["kind"] for entry in board["entries"]] == [
        "funds", "sponsorship_confirmed", "sponsorship_tentative"
    ]
    ledger.close()


def test_the_streamlit_page_builds_and_runs_one_event():
    app = pytest.importorskip("ui.app")

    demo = app.build_demo()
    try:
        app.run_event(demo)
        board = supervisor_board(demo["graph"], demo["config"])
        assert board["pending"]["kind"] == "event_plan"
        assert {result["track"] for result in board["results"]} == {"catering", "sponsorship"}
        assert demo["log"]
    finally:
        app.close_demo(demo)
