"""Part 18: acceptance and restart-safety checks for the V2 event workflow.

These tests follow the specification's section 12 scenarios end to end: one target
across three stalls, mixed confirmed and tentative money, a shortfall after the
stalls fill, a mid-workflow restart, and idempotent approvals.
"""
import json

import pytest

from src.operator import Contact, EventContext, OperatorAgent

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


def agent_with_offers():
    """A fresh operator plus the specification's Rs 20K / 17K / 13K offers."""
    agent = OperatorAgent(EventContext.from_event(EVENT), cafes=CAFES)
    agent.handle("Set a Rs 50,000 target across 3 stalls.")
    plan = agent.context.plan
    plan.add_sponsor("sponsor_20", "Sponsor Twenty")
    plan.add_sponsor("sponsor_17", "Sponsor Seventeen")
    plan.add_sponsor("sponsor_13", "Sponsor Thirteen")
    plan.add_offer("offer_20", "sponsor_20", 20000, status="tentative")
    plan.add_offer("offer_17", "sponsor_17", 17000, status="tentative")
    plan.add_offer("offer_13", "sponsor_13", 13000, status="tentative")
    return agent


def approve(agent, instruction):
    reply = agent.handle(instruction)
    assert agent.context.pending is not None
    assert reply.pending is not None
    print(reply.message)
    agent.handle("Approve.")
    assert agent.context.pending is None


def test_the_50k_three_stall_scenario_matches_the_specification():
    agent = agent_with_offers()
    context = agent.context
    plan = context.plan

    summary = plan.summary()
    assert summary.target_inr == 50000
    assert summary.required_stalls == 3
    assert summary.potential_inr == 0
    assert summary.tentative_inr == 50000
    assert summary.confirmed_inr == 0
    assert summary.shortfall_inr == 50000
    assert summary.slots_open == 3

    approve(agent, "Allocate offer 20.")
    approve(agent, "Allocate offer 13.")
    summary = plan.summary()
    assert summary.confirmed_inr == 33000
    assert summary.tentative_inr == 17000
    assert summary.shortfall_inr == 17000
    assert summary.slots_filled == 2
    assert summary.slots_open == 1
    assert len([item for item in plan.allocations if item.status == "confirmed"]) == 2

    approve(agent, "Allocate offer 17.")
    summary = plan.summary()
    assert summary.confirmed_inr == 50000
    assert summary.tentative_inr == 0
    assert summary.shortfall_inr == 0
    assert summary.slots_filled == 3
    assert summary.slots_open == 0
    assert summary.slot_status == "filled"
    assert summary.revenue_status == "met"


def test_three_filled_stalls_can_still_leave_a_shortfall():
    agent = OperatorAgent(EventContext.from_event(EVENT), cafes=CAFES)
    agent.handle("Set a Rs 50,000 target across 3 stalls.")
    plan = agent.context.plan
    for index, amount in enumerate((15000, 15000, 15000), start=1):
        plan.add_sponsor(f"sponsor_{index}", f"Sponsor {index}")
        plan.add_offer(f"offer_{index}", f"sponsor_{index}", amount, status="tentative")
        approve(agent, f"Allocate offer {index}.")

    summary = plan.summary()
    assert summary.slots_filled == 3
    assert summary.confirmed_inr == 45000
    assert summary.shortfall_inr == 5000
    assert summary.slot_status == "filled"
    assert summary.next_action == "ask_raise_value_or_revise_target"


def test_changing_the_target_keeps_conversations_and_offers():
    agent = OperatorAgent(EventContext.from_event(EVENT), cafes=CAFES)
    agent.handle("Set a Rs 50,000 target across 3 stalls.")
    agent.handle("Find 1 cafe.")
    agent.handle("Contact Campus Brew.")
    contact = agent.context.contacts["cafe_01"]
    before_messages = json.dumps(contact.messages, sort_keys=True)
    plan = agent.context.plan
    plan.add_sponsor("sponsor_20", "Sponsor Twenty")
    plan.add_offer("offer_20", "sponsor_20", 20000, status="tentative")

    agent.handle("Keep the three stalls but lower the target to Rs 45,000.")

    assert agent.context.plan.objective.target_inr == 45000
    assert agent.context.plan.objective.required_stalls == 3
    assert json.dumps(contact.messages, sort_keys=True) == before_messages
    assert any(offer.offer_id == "offer_20" for offer in agent.context.plan.offers)
    assert agent.context.day == 0


def test_a_pending_allocation_survives_a_restart_without_duplicate_money(tmp_path):
    agent = agent_with_offers()
    context = agent.context
    context.contacts["sponsor_20"] = Contact(
        "sponsor_20",
        "Sponsor Twenty",
        status="tentative",
        messages=[{"day": 0, "role": "agent", "subject": "", "body": "hello", "simulated": True}],
    )
    agent.handle("Allocate offer 20.")
    assert context.pending is not None
    message_count = len(context.contacts["sponsor_20"].messages)

    path = tmp_path / "event.json"
    context.save(str(path))
    loaded = EventContext.load(str(path))
    assert loaded.pending is not None
    assert len(loaded.contacts["sponsor_20"].messages) == message_count

    resumed = OperatorAgent(loaded, cafes=CAFES)
    reply = resumed.handle("Approve.")
    assert resumed.context.pending is None
    assert "Confirmed Rs 20,000" in reply.message
    assert loaded.plan.summary().confirmed_inr == 20000
    confirmed = [item for item in loaded.plan.allocations if item.status == "confirmed"]
    assert len(confirmed) == 1
    assert len(loaded.contacts["sponsor_20"].messages) == message_count

    second = resumed.handle("Approve.")
    assert "Nothing is awaiting approval" in second.message
    assert loaded.plan.summary().confirmed_inr == 20000
    assert len([item for item in loaded.plan.allocations if item.status == "confirmed"]) == 1


def test_approving_twice_does_not_duplicate_a_confirmation():
    agent = agent_with_offers()
    agent.handle("Allocate offer 20.")
    agent.handle("Approve.")
    plan = agent.context.plan
    assert plan.summary().confirmed_inr == 20000
    assert len([item for item in plan.allocations if item.status == "confirmed"]) == 1

    reply = agent.handle("Approve.")
    assert "Nothing is awaiting approval" in reply.message
    assert plan.summary().confirmed_inr == 20000
    assert len([item for item in plan.allocations if item.status == "confirmed"]) == 1


def test_a_meeting_request_survives_a_restart_and_is_booked_once(tmp_path):
    agent = OperatorAgent(EventContext.from_event(EVENT), cafes=CAFES)
    agent.handle("Find 1 cafe.")
    agent.handle("Contact Campus Brew.")
    contact = agent.context.contacts["cafe_01"]
    agent.handle("Schedule a meeting with Campus Brew.")
    assert agent.context.pending is not None
    assert agent.context.pending.kind == "schedule_meeting"

    path = tmp_path / "meeting.json"
    agent.context.save(str(path))
    loaded = EventContext.load(str(path))
    resumed = OperatorAgent(loaded, cafes=CAFES)
    reply = resumed.handle("Approve.")
    assert "Meeting with Campus Brew confirmed" in reply.message
    assert contact.meeting is None  # the old object is not the loaded object
    saved_contact = loaded.contacts["cafe_01"]
    assert saved_contact.meeting["status"] == "confirmed"
    assert saved_contact.status == "meeting_scheduled"
    assert resumed.context.pending is None

    second = resumed.handle("Approve.")
    assert "Nothing is awaiting approval" in second.message
    assert loaded.contacts["cafe_01"].meeting["status"] == "confirmed"


def test_a_reloaded_context_is_still_simulation_only(tmp_path):
    agent = agent_with_offers()
    path = tmp_path / "context.json"
    agent.context.save(str(path))
    loaded = EventContext.load(str(path))
    assert loaded.mode == "simulation"
    assert loaded.status in {"sourcing", "awaiting_approval", "approved"}
    assert loaded.plan.objective.target_inr == 50000
    assert loaded.plan.objective.required_stalls == 3


# --------------------------------------------------------------------------- replay


def test_the_seeded_replay_always_produces_the_expected_money():
    from src import replay

    first = replay.run_scenario(replay.CAMPUS_FEST)
    second = replay.run_scenario(replay.CAMPUS_FEST)

    assert first.matches_expected(), first.mismatch()
    assert first.summary["confirmed_inr"] == 50000
    assert first.summary["slots_filled"] == 3
    assert first.summary["shortfall_inr"] == 0
    assert first.summary["revenue_status"] == "met"
    assert all(comparison for comparison in replay.compare_runs(first, second).values())
    assert len(first.events) == len(second.events)
    assert first.events == second.events
    assert first.replies[-1]["message"].startswith("Campus Fest:")


def test_a_saved_replay_is_redacted_and_round_trips(tmp_path):
    from src import replay

    run = replay.run_scenario(replay.CAMPUS_FEST)
    path = run.save(tmp_path / "replay.json")
    data = replay.ReplayRun.load(path)

    assert data["version"] == replay.SCENARIO_VERSION
    assert data["scenario"] == "campus-fest"
    assert data["matches_expected"] is True
    assert data["simulated"] is True
    assert data["context"]["event"]["name"] == "Campus Fest"
    assert len(data["events"]) > 20
    text = path.read_text(encoding="utf-8")
    assert "private" not in text.lower()  # no private counterparty limits in the artefact
    assert "gsk_" not in text
    assert "api_key" not in text.lower()


# --------------------------------------------------------------------------- observability


def test_an_execution_log_redacts_secrets_and_summarises_failures():
    from src import observability

    log = observability.RunLog()
    log.append(
        {
            "event": "task_started",
            "instruction": "use gsk_abcdefghijklmnop and Bearer abc.def.ghi",
            "api_key": "gsk_secret_value",
            "simulated": True,
        }
    )
    log.append(
        {
            "event": "tool_completed",
            "tool": "contact_cafe",
            "ok": False,
            "result": {"error": "no contact called Ghost Cafe"},
            "simulated": True,
        }
    )
    log.append({"event": "tool_retried", "tool": "contact_cafe", "ok": True, "simulated": True})

    assert log.events[0]["api_key"] == observability.MASK
    assert "gsk_" not in log.events[0]["instruction"]
    assert "Bearer" not in log.events[0]["instruction"]
    assert len(log.failures()) == 1
    assert len(log.retries()) == 1
    summary = log.summary()
    assert summary["events"] == 3
    assert summary["failures"] == 1
    assert summary["recovery"]["action"] == "pick_contact"
    assert summary["recovery"]["safe"] is True
    assert summary["simulated"] is True


def test_a_failed_tool_can_be_retried_and_the_retry_is_recorded():
    agent = OperatorAgent(EventContext.from_event(EVENT), cafes=CAFES)
    agent.context.tool_calls.append(
        {
            "day": 0,
            "tool": "get_status",
            "args": {},
            "ok": False,
            "result": {"error": "simulated transient failure"},
            "source": "rules",
            "simulated": True,
        }
    )
    events = []
    reply = agent.handle("Retry the last step.", on_event=events.append)

    names = [event["event"] for event in events]
    assert "tool_retry_started" in names
    assert "tool_retried" in names
    assert "Retried the failed step" in reply.message
    assert any(call.get("tool") == "retry_last" and call.get("ok") for call in reply.tool_calls)
    assert any(
        event["event"] == "tool_retried" and event["ok"] is True for event in events
    )
    assert agent.event_log.retries()


def test_retry_with_no_failure_is_a_safe_no_op():
    agent = OperatorAgent(EventContext.from_event(EVENT), cafes=CAFES)
    reply = agent.handle("Retry the last step.")
    assert "no failed step" in reply.message.lower()
    assert agent.context.plan.summary().confirmed_inr == 0


def test_the_workspace_can_open_the_seeded_replay():
    import streamlit as st

    from ui import workspace

    if "ws_agent" not in st.session_state:
        st.session_state.ws_agent = None
    run = workspace.start_seeded_replay()
    try:
        assert run.matches_expected()
        assert st.session_state.ws_agent is not None
        assert st.session_state.ws_replay["matches_expected"] is True
        assert st.session_state.ws_replay["summary"]["confirmed_inr"] == 50000
    finally:
        workspace.reset_workspace()


def test_the_page_can_run_the_seeded_replay():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from ui import workspace

    at = AppTest.from_file(
        str(workspace.ROOT / "ui" / "app.py"), default_timeout=180
    ).run()
    assert not at.exception
    at = at.sidebar.radio[0].set_value("Agent workspace").run()
    assert not at.exception
    buttons = [
        button for button in at.button if button.label == "Open the Campus Fest replay"
    ]
    assert buttons
    at = buttons[0].click().run()
    assert not at.exception
    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["Confirmed"] == "Rs 50,000"
    assert metrics["Stalls"] == "3/3"
    assert any(
        "matches the seeded outcome" in caption.value for caption in at.caption
    )


