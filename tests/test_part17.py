"""Part 17: the V2 agent workspace and its streamed execution events."""
import datetime as dt
import json

import pytest

from src.counterparty import CounterpartyProfile, CounterpartyReply
from src.objective import plan_from_event
from src.operator import Contact, EventContext, OperatorAgent
from src.event_spec import load_event
from ui import workspace

EVENT = {
    "name": "Campus Fest",
    "people": 500,
    "budget_inr": 200000,
    "date": "2026-12-20",
    "budget_shares": {"catering": 0.55, "decor_goodies": 0.30, "reserve": 0.15},
    "sponsorship_target_inr": 50000,
    "sponsorship_min_inr": 10000,
    "sponsorship_required_stalls": 3,
    "sponsorship_allocation_mode": "flexible",
    "sponsorship_package": "stall placement, event promotion and logo visibility",
    "audience_interests": ["students", "technology", "career"],
    "area": "north",
    "standing_rulings": {"max_advance_pct": 30},
}

CAFES = [
    {
        "cafe_id": "cafe_01",
        "name": "Campus Brew",
        "area": "north",
        "footfall": 1200,
        "interests": ["students", "technology"],
        "past_sponsor": False,
        "budget_range": [10000, 30000],
    }
]

PROFILE = CounterpartyProfile(
    "cafe_01",
    "Campus Brew",
    kind="cafe",
    persona="cautious_cafe",
    open_inr=30000,
    floor_inr=10000,
    ceiling_inr=30000,
    deliverables=("stall placement", "logo visibility"),
    seed=1,
)


# --------------------------------------------------------------------------- events


def test_the_operator_streams_safe_events_as_it_works():
    agent = OperatorAgent(EventContext.from_event(EVENT), cafes=CAFES)
    events = []
    reply = agent.handle(
        "Set a Rs 50,000 target across 3 stalls.",
        on_event=events.append,
    )

    assert reply.message
    assert events[0]["event"] == "task_started"
    assert events[-1]["event"] == "task_completed"
    names = [event["event"] for event in events]
    assert names.count("node_started") == 1
    assert names.count("node_completed") == 1
    assert "tool_requested" in names
    assert "tool_completed" in names
    assert any(event["event"] == "constraint_updated" for event in events)
    assert all(event["simulated"] is True for event in events)
    # The callback receives small plain dictionaries, not live model objects.
    json.dumps(events)


def test_a_message_and_a_reply_emit_conversation_events():
    agent = OperatorAgent(
        EventContext.from_event(EVENT),
        cafes=CAFES,
        counterparties={"cafe_01": PROFILE},
    )
    agent.handle("Set a Rs 50,000 target across 3 stalls.")
    agent.handle("Find 1 cafe.")

    events = []
    agent.handle("Contact Campus Brew.", on_event=events.append)
    assert any(event["event"] == "message_sent" for event in events)

    events = []
    agent.handle("Check replies.", on_event=events.append)
    assert any(event["event"] == "message_received" for event in events)
    received = next(event for event in events if event["event"] == "message_received")
    assert received["name"] == "Campus Brew"
    assert received["act"] == "question"


def test_an_approval_request_is_streamed_with_its_terms():
    agent = OperatorAgent(
        EventContext.from_event(EVENT),
        cafes=CAFES,
        counterparties={"cafe_01": PROFILE},
    )
    agent.handle("Set a Rs 50,000 target across 3 stalls.")
    agent.handle("Find 1 cafe.")
    agent.handle("Contact Campus Brew.")
    for text in (
        "Check replies.",
        "Tell Campus Brew that 500 students over two days, with a stall and logo visibility.",
        "Check replies.",
        "Tell Campus Brew that electricity and furniture are included.",
        "Check replies.",
    ):
        agent.handle(text)

    events = []
    agent.handle("Allocate the top offer.", on_event=events.append)
    requested = [event for event in events if event["event"] == "approval_requested"]
    assert requested
    assert "payload" in requested[0]["approval"] or "summary" in requested[0]["approval"]


# --------------------------------------------------------------------------- withdrawal


def test_withdrawing_a_confirmed_offer_reopens_the_slot():
    plan = plan_from_event(EVENT)
    plan.add_sponsor("cafe_01", "Campus Brew")
    offer = plan.add_offer("offer_1", "cafe_01", 20000, status="tentative")
    plan.propose()
    plan.approve(offer.offer_id)
    plan.confirm(offer.offer_id, "slot_1")

    before = plan.summary()
    assert before.confirmed_inr == 20000
    assert before.slots_filled == 1

    plan.withdraw(offer.offer_id)
    after = plan.summary()
    assert after.confirmed_inr == 0
    assert after.tentative_inr == 0
    assert after.slots_filled == 0
    assert after.slots_open == 3
    slot = next(item for item in plan.slots if item.slot_id == "slot_1")
    assert slot.status == "open"
    assert slot.offer_id is None
    assert slot.sponsor_id is None


def test_withdrawing_a_reserved_offer_does_not_leave_a_ghost_slot():
    plan = plan_from_event(EVENT)
    plan.add_sponsor("cafe_01", "Campus Brew")
    offer = plan.add_offer("offer_1", "cafe_01", 20000, status="tentative")
    plan.propose()
    plan.approve(offer.offer_id)
    assert plan.summary().slots_reserved == 1

    plan.withdraw(offer.offer_id)
    summary = plan.summary()
    assert summary.slots_reserved == 0
    assert summary.slots_open == 3


def test_the_operator_removes_a_withdrawn_counterparty_from_the_plan():
    agent = OperatorAgent(
        EventContext.from_event(EVENT),
        cafes=CAFES,
        counterparties={"cafe_01": PROFILE},
    )
    context = agent.context
    plan = context.plan
    plan.add_sponsor("cafe_01", "Campus Brew")
    offer = plan.add_offer("offer_1", "cafe_01", 30000, status="tentative")
    plan.propose()
    plan.approve(offer.offer_id)
    contact = Contact(
        "cafe_01",
        "Campus Brew",
        status="tentative",
        offer_inr=30000,
        slot_id="slot_1",
    )
    context.contacts["cafe_01"] = contact

    agent._apply_counterparty_reply(
        contact,
        PROFILE,
        CounterpartyReply(text="We have to withdraw.", act="withdraw"),
    )

    summary = plan.summary()
    assert contact.status == "withdrawn"
    assert contact.offer_inr is None
    assert contact.slot_id is None
    assert offer.status == "withdrawn"
    assert summary.confirmed_inr == 0
    assert summary.tentative_inr == 0
    assert summary.slots_reserved == 0
    assert summary.slots_open == 3
    assert context.status == "sourcing"


def test_a_rejected_offer_is_marked_rejected_and_releases_the_reservation():
    agent = OperatorAgent(
        EventContext.from_event(EVENT),
        cafes=CAFES,
        counterparties={"cafe_01": PROFILE},
    )
    plan = agent.context.plan
    plan.add_sponsor("cafe_01", "Campus Brew")
    offer = plan.add_offer("offer_1", "cafe_01", 30000, status="tentative")
    plan.propose()
    plan.approve(offer.offer_id)
    contact = Contact("cafe_01", "Campus Brew", status="tentative", offer_inr=30000)
    agent.context.contacts["cafe_01"] = contact

    agent._apply_counterparty_reply(
        contact,
        PROFILE,
        CounterpartyReply(text="We cannot support it.", act="reject"),
    )

    assert offer.status == "rejected"
    assert plan.summary().slots_reserved == 0
    assert contact.status == "declined"


# --------------------------------------------------------------------------- workspace helpers


def test_the_workspace_brief_is_one_total_across_the_stalls():
    spec = load_event()
    event, errors = workspace.make_workspace_event(
        spec,
        name="Campus Fest",
        event_date=dt.date(2026, 12, 20),
        people=500,
        budget=200000,
        target=50000,
        floor=10000,
        stalls=3,
        area="north",
        package="stall placement, event promotion and logo visibility",
        share_pct=55,
    )
    assert errors == []
    assert event["sponsorship_target_inr"] == 50000
    assert event["sponsorship_required_stalls"] == 3
    assert event["sponsorship_allocation_mode"] == "flexible"

    context = EventContext.from_event(event)
    summary = context.plan.summary()
    assert summary.target_inr == 50000
    assert summary.required_stalls == 3
    assert len(context.plan.slots) == 3


def test_the_workspace_brief_rejects_impossible_constraints():
    spec = load_event()
    _event, errors = workspace.make_workspace_event(
        spec,
        name="Campus Fest",
        event_date=dt.date(2026, 12, 20),
        people=500,
        budget=200000,
        target=5000,
        floor=10000,
        stalls=3,
        area="north",
        package="stall",
        share_pct=55,
    )
    assert any("minimum offer" in error.lower() for error in errors)

    _event, errors = workspace.make_workspace_event(
        spec,
        name="",
        event_date=dt.date(2026, 12, 20),
        people=500,
        budget=200000,
        target=50000,
        floor=10000,
        stalls=0,
        area="north",
        package="stall",
        share_pct=55,
    )
    assert any("name" in error.lower() for error in errors)
    assert any("stall" in error.lower() for error in errors)


def test_a_streamed_event_is_short_and_readable():
    event = {
        "event": "message_received",
        "day": 4,
        "name": "Campus Brew",
        "act": "counteroffer",
        "text": "We could consider Rs 15,000. " * 40,
        "simulated": True,
    }
    line = workspace.format_event(event)
    assert "Campus Brew" in line
    assert "counteroffer" in line
    assert len(line) < 400
    assert "Rs 15,000" in line

    money = workspace.format_event(
        {"event": "ledger_updated", "day": 3, "confirmed_inr": 33000, "tentative_inr": 17000}
    )
    assert "Rs 33,000" in money
    assert "Rs 17,000" in money


def test_the_compact_result_summary_never_dumps_a_live_object():
    assert workspace.summarise_result({"confirmed": [{"amount_inr": 1000}]}) == "confirmed: 1 item(s)"
    assert workspace.summarise_result({"error": "no contact"}) == "error: no contact"
    text = workspace.summarise_result({"replies": [{} for _ in range(90)]})
    assert text == "replies: 90 item(s)"


# --------------------------------------------------------------------------- page


def test_the_workspace_page_starts_and_accepts_a_chat_turn():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    root = workspace.ROOT
    at = AppTest.from_file(str(root / "ui" / "app.py"), default_timeout=180).run()
    assert not at.exception

    at = at.sidebar.radio[0].set_value("Agent workspace").run()
    assert not at.exception
    at = [button for button in at.button if button.label == "Open the agent workspace"][0]
    at = at.click().run()
    assert not at.exception
    assert any(tab.label == "Agent" for tab in at.tabs)

    at = at.chat_input[0].set_value("Find 3 cafes.").run()
    assert not at.exception
    assert any(tab.label.startswith("Contacts (3)") for tab in at.tabs)
    assert any(metric.label == "Target" for metric in at.metric)


def test_the_chat_first_brief_starts_the_workspace():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(
        str(workspace.ROOT / "ui" / "app.py"), default_timeout=180
    ).run()
    assert not at.exception
    assert at.sidebar.radio[0].value == "Agent workspace"
    assert at.text_area[0].label == "Brief"

    at.text_area[0].set_value(
        "I need Rs 50,000 total sponsorship through three stalls. Find cafes."
    )
    at = [button for button in at.button if button.label == "Start from this brief"][0]
    at = at.click().run()
    assert not at.exception

    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["Target"] == "Rs 50,000"
    assert metrics["Guests"] == "500"
    assert any(
        tab.label.startswith("Contacts (") and tab.label != "Contacts (0)"
        for tab in at.tabs
    )
