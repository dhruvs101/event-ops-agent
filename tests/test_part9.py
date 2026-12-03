"""Part 9: drafted outreach, the bounded negotiator, and rulings that persist."""
import json
from types import SimpleNamespace

import pytest

from src.clock import Clock
from src.draft import draft_outreach, template
from src.event_spec import load_event
from src.graph import build_graph
from src.mailbox import Mailbox
from src.negotiator import MAX_TOOL_STEPS, negotiate
from src.persistence import open_checkpointer, open_store
from src.rules import quote_flags
from src.rulings import apply, effective_rulings, load, record
from src.runner import decide, pending_payload, run_or_resume, thread_config, tick, waiting_payload
from src.state import new_thread
from src.vendor_profile import PROFILES

EVENT = load_event("spec/event.json")  # 80 people, catering budget 22,000, cap 275/head
PROFILE = PROFILES["cat_01"]


def labels(label="quote_received"):
    return json.dumps({"label": label, "reason": "test"})


def quote(price, advance=None, vendor_id="cat_01"):
    return {"vendor_id": vendor_id, "price_per_head": price, "advance_pct": advance}


# ---- fake tool-calling client for the negotiator ----

def call(name, args=None, call_id="c1"):
    return SimpleNamespace(
        id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args or {}))
    )


def ai(*calls, content=""):
    return SimpleNamespace(content=content, tool_calls=list(calls))


class ToolClient:
    """Returns the queued assistant messages in order, like a real tool-calling model."""

    def __init__(self, *messages):
        self.messages = list(messages)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        message = self.messages.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def tool_names(request):
    return [item["function"]["name"] for item in request["tools"]]


def tool_results(request):
    return [
        json.loads(message["content"])
        for message in request["messages"]
        if message.get("role") == "tool"
    ]


# ================================================================ F5: drafting

def test_a_good_draft_is_returned_unchanged(make_client):
    body = "We are organising GDG Campus Meetup for 80 people on 2026-12-20."
    client = make_client(json.dumps({"subject": "Catering quote", "body": body}))

    draft = draft_outreach(EVENT, PROFILE, client=client)

    assert draft == {"subject": "Catering quote", "body": body, "source": "llm"}
    assert len(client.calls) == 1


def test_a_draft_missing_the_date_is_retried_once(make_client):
    bad = "We are organising GDG Campus Meetup for 80 people."
    good = "We are organising GDG Campus Meetup for 80 people on 2026-12-20."
    client = make_client(
        json.dumps({"subject": "Quote", "body": bad}),
        json.dumps({"subject": "Quote", "body": good}),
    )

    draft = draft_outreach(EVENT, PROFILE, client=client)

    assert draft["body"] == good
    assert len(client.calls) == 2
    assert "the date (2026-12-20)" in client.calls[1]["messages"][1]["content"]


def test_two_bad_drafts_fall_back_to_the_template(make_client):
    bad = json.dumps({"subject": "Quote", "body": "We can cater for you."})
    client = make_client(bad, bad)

    draft = draft_outreach(EVENT, PROFILE, client=client)

    assert draft["source"] == "template"
    assert EVENT["date"] in draft["body"]
    assert str(EVENT["people"]) in draft["body"]
    assert len(client.calls) == 2


def test_the_template_states_the_advance_limit_as_a_request():
    body = template(EVENT, PROFILE, 40)["body"]

    assert "up to 40%" in body
    assert "guarantee" not in body.lower()


# ================================================================ F6: negotiator

def test_an_over_cap_quote_is_countered_at_the_cap():
    client = ToolClient(
        ai(call("budget_headroom", {"track": "catering"})),
        ai(call("propose_counter", {"price_per_head": 330, "advance_pct": 30})),
    )

    decision = negotiate(
        event=EVENT, track="catering", vendor_id="cat_01",
        quote=quote(330, 30), history=[quote(330, 30)], client=client,
    )

    assert decision["action"] == "counter"
    assert decision["price_per_head"] == 275  # exactly the cap, not 330
    assert decision["clamped"] is True
    assert len(client.requests) == 2
    assert set(tool_names(client.requests[0])) == {
        "budget_headroom", "quote_history", "propose_counter", "accept_quote", "escalate",
    }
    assert tool_results(client.requests[1])[0]["cap_per_head"] == 275


def test_a_second_counter_is_refused_and_the_agent_escalates():
    client = ToolClient(
        ai(call("propose_counter", {"price_per_head": 330, "advance_pct": 30})),
        ai(call("escalate", {"reason": "vendor held at 330"})),
    )

    decision = negotiate(
        event=EVENT, track="catering", vendor_id="cat_01",
        quote=quote(330, 30), history=[quote(330, 30)], counters_used=1, client=client,
    )

    assert decision["action"] == "escalate"
    assert decision["reason"] == "vendor held at 330"
    assert len(client.requests) == 2
    assert any("no counter offers left" in result.get("error", "")
               for result in tool_results(client.requests[1]))


def test_a_quote_within_cap_is_accepted_without_a_counter():
    client = ToolClient(ai(call("accept_quote")))

    decision = negotiate(
        event=EVENT, track="catering", vendor_id="cat_01",
        quote=quote(260, 20), history=[quote(260, 20)], client=client,
    )

    assert decision["action"] == "accept"
    assert len(client.requests) == 1
    assert all(not message.get("tool_calls") for message in client.requests[0]["messages"])


def test_the_step_budget_escalates_with_no_decision():
    client = ToolClient(*[ai(call("budget_headroom", {"track": "catering"}))
                          for _ in range(MAX_TOOL_STEPS + 2)])

    decision = negotiate(
        event=EVENT, track="catering", vendor_id="cat_01",
        quote=quote(330, 30), history=[quote(330, 30)], client=client,
    )

    assert decision == {"action": "escalate", "reason": "no_decision"}
    assert len(client.requests) == MAX_TOOL_STEPS


def test_the_advance_is_clamped_to_the_limit():
    client = ToolClient(ai(call("propose_counter", {"price_per_head": 250, "advance_pct": 60})))

    decision = negotiate(
        event=EVENT, track="catering", vendor_id="cat_01",
        quote=quote(250, 60), history=[quote(250, 60)], client=client,
    )

    assert decision["price_per_head"] == 250
    assert decision["advance_pct"] == 30
    assert decision["clamped"] is True


def test_a_counter_never_exceeds_the_vendors_price():
    client = ToolClient(ai(call("propose_counter", {"price_per_head": 270, "advance_pct": 20})))

    decision = negotiate(
        event=EVENT, track="catering", vendor_id="cat_01",
        quote=quote(250, 20), history=[quote(250, 20)], client=client,
    )

    assert decision["price_per_head"] == 250  # the vendor asked 250; we do not bid above it


def test_a_counter_never_offers_more_advance_than_the_vendor_asked():
    client = ToolClient(ai(call("propose_counter", {"price_per_head": 250, "advance_pct": 30})))

    decision = negotiate(
        event=EVENT, track="catering", vendor_id="cat_01",
        quote=quote(250, 20), history=[quote(250, 20)], client=client,
    )

    assert decision["advance_pct"] == 20


def test_an_operator_ruling_can_raise_the_advance_limit():
    client = ToolClient(ai(call("accept_quote")))

    decision = negotiate(
        event=EVENT, track="catering", vendor_id="cat_01",
        quote=quote(250, 40), history=[quote(250, 40)], max_advance_pct=40, client=client,
    )

    assert decision["action"] == "accept"


def test_the_quote_history_tool_returns_every_quote():
    client = ToolClient(
        ai(call("quote_history", {"vendor_id": "cat_01"})),
        ai(call("accept_quote")),
    )
    history = [quote(330, 30), quote(310, 30)]

    negotiate(
        event=EVENT, track="catering", vendor_id="cat_01",
        quote=quote(310, 30), history=history, client=client,
    )

    results = tool_results(client.requests[1])
    assert results[0]["quotes"] == history


def test_the_counter_is_sent_and_the_thread_escalates_when_the_vendor_holds(tmp_path, make_client):
    sent = []

    def vendor(vendor_id, kind, round_no):
        sent.append((kind, round_no))
        return "Rs 330 per head."

    def negotiator(vendor_id, quote, history, counters_used):
        if counters_used == 0:
            return {"action": "counter", "price_per_head": 275, "advance_pct": 30, "clamped": False}
        return {"action": "escalate", "reason": "vendor_held"}

    saver = open_checkpointer(str(tmp_path / "t.db"))
    graph = build_graph(
        client=make_client(labels()),
        vendor=vendor,
        checkpointer=saver,
        event=EVENT,
        track="catering",
        negotiator=negotiator,
    )
    config = thread_config("e", "cat_01")

    _, state = run_or_resume(graph, config, new_thread("cat_01"))

    assert state["status"] == "needs_approval"
    assert state["renegotiations"] == 1
    assert state["counter"]["price_per_head"] == 275
    assert ("counter", 2) in sent
    assert any("counter offered: Rs 275" in entry for entry in state["log"])
    payload = pending_payload(graph, config)
    assert payload["flags"] == ["over_budget"]
    assert payload["reason"] == "vendor_held"
    saver.conn.close()


def test_the_negotiator_works_in_the_waiting_workflow(tmp_path, make_client):
    db = str(tmp_path / "t.db")
    saver = open_checkpointer(db)
    box = Mailbox(db)
    clock = Clock(db)
    calls = []

    def vendor(vendor_id, kind, round_no):
        calls.append((kind, round_no))
        return "Rs 330 per head."

    def negotiator(vendor_id, quote, history, counters_used):
        if counters_used == 0:
            return {"action": "counter", "price_per_head": 275, "advance_pct": 30, "clamped": False}
        return {"action": "escalate", "reason": "vendor_held"}

    graph = build_graph(
        client=make_client(labels()),
        vendor=vendor,
        checkpointer=saver,
        event=EVENT,
        track="catering",
        mailbox=box,
        clock=clock,
        event_name="e",
        delay_for=lambda vendor_id: 2,
        negotiator=negotiator,
    )
    config = thread_config("e", "cat_01")

    _, state = run_or_resume(graph, config, new_thread("cat_01"))
    assert state["status"] == "waiting"
    assert state["renegotiations"] == 0

    # Day 2: the over-cap quote is delivered, countered, and the reply is scheduled for day 4.
    now, resumed = tick(graph, "e", ["cat_01"], box, clock, days=2)
    assert now == 2
    state = resumed["cat_01"]
    assert state["status"] == "waiting"
    assert state["renegotiations"] == 1
    assert state["counter"]["price_per_head"] == 275
    assert waiting_payload(graph, config) is not None

    # Day 4: the vendor holds; the second negotiation hands the thread to the operator.
    now, resumed = tick(graph, "e", ["cat_01"], box, clock, days=2)
    assert now == 4
    assert resumed["cat_01"]["status"] == "needs_approval"
    assert waiting_payload(graph, config) is None
    assert pending_payload(graph, config)["reason"] == "vendor_held"
    assert ("counter", 2) in calls
    saver.conn.close()
    box.close()
    clock.close()


# ================================================================ F7: rulings

def test_a_ruling_clears_a_flag_for_the_same_event(tmp_path):
    store = open_store(str(tmp_path / "t.db"))
    record(store, "e", {"max_advance_pct": 40})

    cleared = apply(
        store, "e", ["advance_above_limit"],
        quote={"price_per_head": 250, "advance_pct": 35}, event=EVENT, track="catering",
    )

    assert cleared == ["advance_above_limit"]
    assert quote_flags({"price_per_head": 250, "advance_pct": 35}, EVENT, "catering",
                       load(store, "e")) == []
    assert quote_flags({"price_per_head": 250, "advance_pct": 45}, EVENT, "catering",
                       load(store, "e")) == ["advance_above_limit"]
    store.conn.close()


def test_a_ruling_does_not_affect_another_event(tmp_path):
    store = open_store(str(tmp_path / "t.db"))
    record(store, "e", {"max_advance_pct": 40})

    assert load(store, "other") == {}
    assert apply(store, "other", ["advance_above_limit"]) == []
    store.conn.close()


def test_a_ruling_only_loosens_a_limit(tmp_path):
    store = open_store(str(tmp_path / "t.db"))
    record(store, "e", {"max_advance_pct": 40})
    record(store, "e", {"max_advance_pct": 30})
    record(store, "e", {"over_budget_tolerance_inr": 800})
    record(store, "e", {"over_budget_tolerance_inr": 500})

    assert load(store, "e") == {"max_advance_pct": 40, "over_budget_tolerance_inr": 800}
    store.conn.close()


def test_a_ruling_survives_reopening_the_store(tmp_path):
    path = str(tmp_path / "t.db")
    store = open_store(path)
    record(store, "e", {"max_advance_pct": 40})
    store.conn.close()

    reopened = open_store(path)

    assert load(reopened, "e") == {"max_advance_pct": 40}
    reopened.conn.close()


def test_an_unknown_ruling_key_is_refused(tmp_path):
    store = open_store(str(tmp_path / "t.db"))
    with pytest.raises(ValueError, match="unknown ruling"):
        record(store, "e", {"free_money": 100})
    store.conn.close()


def test_an_over_budget_tolerance_is_measured_in_totals(tmp_path):
    store = open_store(str(tmp_path / "t.db"))
    record(store, "e", {"over_budget_tolerance_inr": 500})

    at_limit = {"price_per_head": 281, "advance_pct": None}  # 22,480 <= 22,500
    over_limit = {"price_per_head": 282, "advance_pct": None}  # 22,560 > 22,500

    assert quote_flags(at_limit, EVENT, "catering", load(store, "e")) == []
    assert quote_flags(over_limit, EVENT, "catering", load(store, "e")) == ["over_budget"]
    store.conn.close()


def test_accepting_an_advance_exception_records_a_ruling(tmp_path, make_client):
    path = str(tmp_path / "t.db")
    store = open_store(path)
    saver = open_checkpointer(path)
    graph = build_graph(
        client=make_client(labels()),
        vendor=lambda v, k, r: "Rs 250 per head, 60% advance.",
        checkpointer=saver,
        event=EVENT,
        track="catering",
        on_ruling=lambda ruling: record(store, "e", ruling),
    )
    config = thread_config("e", "cat_04")
    run_or_resume(graph, config, new_thread("cat_04"))

    assert pending_payload(graph, config)["flags"] == ["advance_above_limit"]
    state = decide(graph, config, {"decision": "accept"})

    assert state["status"] == "approved_exception"
    assert load(store, "e") == {"max_advance_pct": 60}
    assert any("ruling recorded" in entry for entry in state["log"])
    saver.conn.close()
    store.conn.close()


def test_a_second_run_does_not_flag_the_same_advance(tmp_path, make_client):
    path = str(tmp_path / "t.db")
    store = open_store(path)
    record(store, "e", {"max_advance_pct": 60})

    saver = open_checkpointer(path)
    graph = build_graph(
        client=make_client(labels()),
        vendor=lambda v, k, r: "Rs 250 per head, 60% advance.",
        checkpointer=saver,
        event=EVENT,
        track="catering",
        rulings=load(store, "e"),
    )
    config = thread_config("e", "cat_04_again")
    _, state = run_or_resume(graph, config, new_thread("cat_04_again"))

    assert state["status"] == "quoted"
    assert pending_payload(graph, config) is None
    assert any("operator ruling cleared: advance_above_limit" in entry for entry in state["log"])
    saver.conn.close()
    store.conn.close()


def test_effective_rulings_keep_the_event_rules_and_add_the_operators():
    merged = effective_rulings(EVENT, {"max_advance_pct": 40})

    assert merged["max_advance_pct"] == 40
    assert merged["never_exceed_track_budget"] is True
