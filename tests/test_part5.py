import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.event_spec import load_event
from src.graph import build_graph
from src.mock_vendor import get_reply
from src.offline_client import offline_client
from src.persistence import open_checkpointer
from src.rules import quote_flags, rank_quotes, shortlist, track_flags
from src.runner import (
    collect_quotes,
    decide,
    pending_payload,
    run_event,
    run_or_resume,
    thread_config,
    track_thread_config,
)
from src.state import new_thread
from src.track_graph import build_track_graph, new_track

EVENT = load_event("spec/event.json")  # 80 people, catering budget 22,000, max advance 30%
ALL = ["cat_01", "cat_02", "cat_03", "cat_04", "cat_05"]
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def open_vendor_graph(db_path, vendor=get_reply):
    saver = open_checkpointer(str(db_path))
    graph = build_graph(
        client=offline_client(), vendor=vendor, checkpointer=saver, event=EVENT, track="catering"
    )
    return graph, saver


def quote(vendor_id, price, advance=None, status="quoted"):
    return {"vendor_id": vendor_id, "price_per_head": price, "advance_pct": advance, "status": status}


# ---- rules.py ----

def test_a_price_at_the_ceiling_is_clean():
    assert quote_flags({"price_per_head": 275, "advance_pct": None}, EVENT, "catering") == []


def test_a_price_over_the_ceiling_is_flagged():
    flags = quote_flags({"price_per_head": 276, "advance_pct": None}, EVENT, "catering")
    assert flags == ["over_budget"]


def test_an_advance_over_the_limit_is_flagged_and_at_the_limit_is_not():
    assert quote_flags({"price_per_head": 250, "advance_pct": 30}, EVENT, "catering") == []
    flags = quote_flags({"price_per_head": 250, "advance_pct": 31}, EVENT, "catering")
    assert flags == ["advance_above_limit"]


def test_both_rules_can_break_at_once():
    flags = quote_flags({"price_per_head": 300, "advance_pct": 60}, EVENT, "catering")
    assert flags == ["over_budget", "advance_above_limit"]


def test_ranking_is_cheapest_first_then_smaller_advance():
    quotes = [quote("b", 250, 40), quote("a", 250, 20), quote("c", 240)]
    assert [q["vendor_id"] for q in rank_quotes(quotes)] == ["c", "a", "b"]


def test_a_shortlist_keeps_three():
    quotes = [quote(v, p) for v, p in [("a", 250), ("b", 240), ("c", 260), ("d", 230)]]
    assert [q["vendor_id"] for q in shortlist(quotes)] == ["d", "b", "a"]


def test_track_flags_for_too_few_vendors():
    assert track_flags([]) == ["no_vendors_left"]
    assert track_flags([quote("a", 250)]) == ["only_one_vendor_left"]
    assert track_flags([quote("a", 250), quote("b", 260)]) == []


# ---- the vendor thread pauses on a rule break ----

def test_a_clean_quote_does_not_pause(tmp_path):
    graph, saver = open_vendor_graph(tmp_path / "t.db")
    config = thread_config("e", "cat_01")
    _, state = run_or_resume(graph, config, new_thread("cat_01"))
    assert state["status"] == "quoted"
    assert pending_payload(graph, config) is None
    saver.conn.close()


def test_an_over_budget_quote_pauses_the_thread(tmp_path):
    graph, saver = open_vendor_graph(tmp_path / "t.db")
    config = thread_config("e", "cat_03")
    run_or_resume(graph, config, new_thread("cat_03"))
    payload = pending_payload(graph, config)
    assert payload["kind"] == "rule_break"
    assert payload["flags"] == ["over_budget"]
    assert payload["quote"]["price_per_head"] == 290
    assert graph.get_state(config).values["status"] == "needs_approval"
    saver.conn.close()


def test_a_big_advance_pauses_the_thread(tmp_path):
    graph, saver = open_vendor_graph(tmp_path / "t.db")
    config = thread_config("e", "cat_04")
    run_or_resume(graph, config, new_thread("cat_04"))
    assert pending_payload(graph, config)["flags"] == ["advance_above_limit"]
    saver.conn.close()


@pytest.mark.parametrize(
    "decision, expected_status", [("accept", "approved_exception"), ("reject", "dropped")]
)
def test_the_operator_decision_finishes_the_thread(tmp_path, decision, expected_status):
    graph, saver = open_vendor_graph(tmp_path / "t.db")
    config = thread_config("e", "cat_03")
    run_or_resume(graph, config, new_thread("cat_03"))
    state = decide(graph, config, {"decision": decision})
    assert state["status"] == expected_status
    assert f"operator decided: {decision}" in state["log"][-1]
    assert pending_payload(graph, config) is None
    saver.conn.close()


def test_a_bad_decision_is_refused_and_the_thread_keeps_waiting(tmp_path):
    graph, saver = open_vendor_graph(tmp_path / "t.db")
    config = thread_config("e", "cat_03")
    run_or_resume(graph, config, new_thread("cat_03"))
    with pytest.raises(ValueError):
        decide(graph, config, {"decision": "maybe"})
    assert pending_payload(graph, config) is not None
    # The refusal must not poison the thread: a correct answer still works afterwards.
    assert decide(graph, config, {"decision": "accept"})["status"] == "approved_exception"
    saver.conn.close()


def test_deciding_on_a_thread_that_is_not_waiting_is_refused(tmp_path):
    graph, saver = open_vendor_graph(tmp_path / "t.db")
    config = thread_config("e", "cat_01")
    run_or_resume(graph, config, new_thread("cat_01"))
    with pytest.raises(ValueError):
        decide(graph, config, {"decision": "accept"})
    saver.conn.close()


def test_a_waiting_thread_is_not_rerun(tmp_path):
    contacts = []

    def counting_vendor(vendor_id, kind, round_no):
        contacts.append(vendor_id)
        return get_reply(vendor_id, kind, round_no)

    graph, saver = open_vendor_graph(tmp_path / "t.db", vendor=counting_vendor)
    config = thread_config("e", "cat_03")
    run_or_resume(graph, config, new_thread("cat_03"))
    seen = len(contacts)
    how, _ = run_or_resume(graph, config, new_thread("cat_03"))
    assert how == "waiting"
    assert len(contacts) == seen
    saver.conn.close()


def test_a_waiting_thread_survives_a_restart(tmp_path):
    graph, saver = open_vendor_graph(tmp_path / "t.db")
    config = thread_config("e", "cat_03")
    run_or_resume(graph, config, new_thread("cat_03"))
    saver.conn.close()  # the process is gone

    graph, saver = open_vendor_graph(tmp_path / "t.db")  # restart
    assert pending_payload(graph, config)["flags"] == ["over_budget"]
    assert decide(graph, config, {"decision": "accept"})["status"] == "approved_exception"
    saver.conn.close()


def test_only_eligible_quotes_are_collected(tmp_path):
    graph, saver = open_vendor_graph(tmp_path / "t.db")
    run_event(graph, "e", ALL)  # cat_03 and cat_04 are waiting, cat_05 was dropped
    assert [q["vendor_id"] for q in collect_quotes(graph, "e", ALL)] == ["cat_01", "cat_02"]
    decide(graph, thread_config("e", "cat_03"), {"decision": "reject"})
    decide(graph, thread_config("e", "cat_04"), {"decision": "accept"})
    collected = collect_quotes(graph, "e", ALL)
    assert [(q["vendor_id"], q["status"]) for q in collected] == [
        ("cat_01", "quoted"), ("cat_02", "quoted"), ("cat_04", "approved_exception"),
    ]
    saver.conn.close()


def test_without_an_event_no_rule_is_checked(tmp_path):
    saver = open_checkpointer(str(tmp_path / "t.db"))
    graph = build_graph(client=offline_client(), checkpointer=saver)  # no event
    _, state = run_or_resume(graph, thread_config("e", "cat_03"), new_thread("cat_03"))
    assert state["status"] == "quoted"
    saver.conn.close()


# ---- the track shortlist ----

def open_track_graph(db_path):
    saver = open_checkpointer(str(db_path))
    return build_track_graph(checkpointer=saver), saver


def test_the_track_pauses_with_a_ranked_shortlist(tmp_path):
    graph, saver = open_track_graph(tmp_path / "t.db")
    config = track_thread_config("e", "catering")
    quotes = [quote("cat_01", 260), quote("cat_02", 240), quote("cat_04", 250, 60, "approved_exception")]
    run_or_resume(graph, config, new_track("e", "catering", quotes))
    payload = pending_payload(graph, config)
    assert payload["kind"] == "shortlist"
    assert [q["vendor_id"] for q in payload["shortlist"]] == ["cat_02", "cat_04", "cat_01"]
    saver.conn.close()


@pytest.mark.parametrize("decision, status", [("approve", "approved"), ("reject", "rejected")])
def test_the_track_decision(tmp_path, decision, status):
    graph, saver = open_track_graph(tmp_path / "t.db")
    config = track_thread_config("e", "catering")
    run_or_resume(graph, config, new_track("e", "catering", [quote("a", 250), quote("b", 260)]))
    assert decide(graph, config, {"decision": decision})["status"] == status
    saver.conn.close()


def test_one_vendor_left_is_a_rule_break(tmp_path):
    graph, saver = open_track_graph(tmp_path / "t.db")
    config = track_thread_config("e", "catering")
    run_or_resume(graph, config, new_track("e", "catering", [quote("a", 250)]))
    payload = pending_payload(graph, config)
    assert payload["kind"] == "rule_break"
    assert payload["flags"] == ["only_one_vendor_left"]
    saver.conn.close()


def test_an_empty_shortlist_cannot_be_approved(tmp_path):
    graph, saver = open_track_graph(tmp_path / "t.db")
    config = track_thread_config("e", "catering")
    run_or_resume(graph, config, new_track("e", "catering", []))
    payload = pending_payload(graph, config)
    assert payload["flags"] == ["no_vendors_left"]
    assert payload["options"] == ["reject"]
    with pytest.raises(ValueError):
        decide(graph, config, {"decision": "approve"})
    assert decide(graph, config, {"decision": "reject"})["status"] == "rejected"
    saver.conn.close()


# ---- the operator console, one process per command ----

def console(cwd, db, *words):
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}
    return subprocess.run(
        [sys.executable, "-m", "scripts.operator_console", *words, "--offline", "--db", str(db)],
        cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8",
    )


def test_the_whole_approval_flow_across_separate_processes(tmp_path):
    db = tmp_path / "console.db"

    first = console(tmp_path, db, "run")
    assert first.returncode == 0, first.stderr
    assert "PENDING cat_03: over_budget" in first.stdout
    assert "PENDING cat_04: advance_above_limit" in first.stdout
    assert "waits until every vendor thread is settled" in first.stdout

    assert "status is now dropped" in console(tmp_path, db, "decide", "cat_03", "reject").stdout
    assert "status is now approved_exception" in console(tmp_path, db, "decide", "cat_04", "accept").stdout

    second = console(tmp_path, db, "run")
    assert "PENDING catering: shortlist | shortlist: cat_02 (Rs 240), cat_04 (Rs 250), cat_01 (Rs 260)" in second.stdout

    assert "status is now approved" in console(tmp_path, db, "decide", "catering", "approve").stdout
    last = console(tmp_path, db, "run")
    assert "TRACK catering approved (skipped)" in last.stdout
    assert "PENDING" not in last.stdout


def test_the_console_refuses_a_bad_decision(tmp_path):
    db = tmp_path / "console.db"
    console(tmp_path, db, "run")
    bad = console(tmp_path, db, "decide", "cat_03", "maybe")
    assert bad.returncode != 0
    assert "decision must be accept or reject" in bad.stderr
