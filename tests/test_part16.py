"""Part 16: realistic simulated counterparties and the operator's reply loop."""
import json

import pytest

from src.counterparty import (
    CounterpartyProfile,
    CounterpartyReply,
    CounterpartyState,
    LLMCounterparty,
    PERSONAS,
    RoutedCounterparty,
    ScriptedCounterparty,
    default_profiles,
    profile_from_cafe,
    profile_from_vendor,
)
from src.operator import Contact, EventContext, OperatorAgent, rules_interpret

EVENT = {
    "name": "Campus Fest",
    "people": 500,
    "budget_inr": 200000,
    "date": "2026-12-20",
    "budget_shares": {"catering": 0.55, "decor_goodies": 0.30, "reserve": 0.15},
    "sponsorship_target_inr": 0,
    "sponsorship_min_inr": 10000,
    "sponsorship_required_stalls": 1,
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


def conversation(*agent_bodies):
    messages = []
    for body in agent_bodies:
        messages.append({"role": "agent", "kind": "outreach", "body": body})
        messages.append({"role": "contact", "body": "(previous reply)"})
    return messages


def agent_messages(*bodies):
    return [{"role": "agent", "kind": "outreach", "body": body} for body in bodies]


# --------------------------------------------------------------------------- profiles


def test_impossible_private_limits_are_rejected():
    with pytest.raises(ValueError):
        CounterpartyProfile(
            "bad", "Bad", open_inr=10000, floor_inr=20000, ceiling_inr=30000
        )
    with pytest.raises(ValueError):
        CounterpartyProfile("bad", "Bad", persona="not_a_persona")


def test_the_public_view_never_reveals_the_floor_or_ceiling():
    view = PROFILE.public_view()
    assert view["opening_inr"] == 30000
    assert "floor_inr" not in view
    assert "ceiling_inr" not in view
    assert "max_advance_pct" not in view
    assert view["simulated"] is True
    assert PROFILE.private_view()["floor_inr"] == 10000


def test_a_profile_round_trips_with_every_private_field():
    loaded = CounterpartyProfile.from_dict(PROFILE.to_dict())
    assert loaded == PROFILE


def test_a_cafe_profile_uses_the_directory_budget_range():
    profile = profile_from_cafe(CAFES[0])
    assert profile.persona == "cautious_cafe"
    assert (profile.floor_inr, profile.open_inr, profile.ceiling_inr) == (10000, 30000, 30000)
    warm = profile_from_cafe({**CAFES[0], "past_sponsor": True})
    assert warm.persona == "noncommittal_sponsor"
    assert warm.requires_internal_approval is True


def test_a_vendor_profile_maps_the_persona_and_keeps_a_private_floor():
    flaky = profile_from_vendor(
        {"vendor_id": "cat_05", "name": "Flavours", "temperament": "flaky", "price_per_head": 230}
    )
    assert flaky.persona == "unreliable_vendor"
    assert flaky.floor_inr == 210
    assert flaky.open_inr == 230
    stubborn = profile_from_vendor(
        {"vendor_id": "cat_09", "name": "Old Guard", "temperament": "stubborn", "price_per_head": 300}
    )
    assert stubborn.persona == "experienced_caterer"


def test_default_profiles_cover_every_specification_persona():
    profiles = default_profiles()
    assert set(profile.persona for profile in profiles.values()) == set(PERSONAS)
    assert len(profiles) == 5


# --------------------------------------------------------------------------- scripted


def test_a_cautious_cafe_asks_before_it_quotes_money():
    sim = ScriptedCounterparty()
    state = CounterpartyState()

    first = sim.reply(PROFILE, state, agent_messages("Hello, would you sponsor us?"))
    assert first.act == "question"
    assert first.offer_inr is None
    assert "footfall" in first.text.lower()
    state.absorb(first)

    second = sim.reply(
        PROFILE,
        state,
        agent_messages(
            "Hello, would you sponsor us?",
            "500 students over two days, with stall placement and logo visibility.",
        ),
    )
    assert second.act == "question"
    assert second.offer_inr is None
    state.absorb(second)

    third = sim.reply(
        PROFILE,
        state,
        agent_messages(
            "Hello, would you sponsor us?",
            "500 students over two days, with stall placement and logo visibility.",
            "Electricity and furniture are included.",
        ),
    )
    assert third.act == "counteroffer"
    assert third.offer_inr == 30000
    assert "subject to the final deliverables" in third.text.lower()


def test_a_cautious_cafe_never_quotes_below_its_private_floor():
    sim = ScriptedCounterparty()
    state = CounterpartyState(rounds=2)
    reply = sim.reply(
        PROFILE,
        state,
        agent_messages(
            "Hello",
            "Details",
            "We can only do Rs 5,000 in total.",
        ),
    )
    assert reply.act == "counteroffer"
    assert reply.offer_inr == 10000


def test_an_experienced_caterer_opens_high_and_concedes_without_breaching_the_floor():
    profile = CounterpartyProfile(
        "cat_01",
        "Experienced Caterer",
        kind="vendor",
        persona="experienced_caterer",
        open_inr=260,
        floor_inr=240,
        ceiling_inr=280,
        advance_pct=20,
        max_advance_pct=30,
    )
    sim = ScriptedCounterparty()
    state = CounterpartyState()
    bodies = ["Please quote for 500 guests."]
    offers = []
    for _ in range(4):
        reply = sim.reply(profile, state, agent_messages(*bodies))
        state.absorb(reply)
        if reply.offer_inr is not None:
            offers.append(reply.offer_inr)
        bodies.append("Can you do better?")
    assert offers[0] == 260
    assert all(offer >= profile.floor_inr for offer in offers)
    assert offers == sorted(offers, reverse=True)


def test_an_unreliable_vendor_delays_and_can_withdraw():
    profile = CounterpartyProfile(
        "cat_05",
        "Unreliable Vendor",
        kind="vendor",
        persona="unreliable_vendor",
        open_inr=230,
        floor_inr=210,
        ceiling_inr=250,
        reply_delay_days=2,
        seed=3,
    )
    sim = ScriptedCounterparty()
    bodies = ["Outreach"]
    state = CounterpartyState()
    first = sim.reply(profile, state, agent_messages(*bodies))
    assert first.act == "incomplete"
    assert first.delay_days == 2
    state.absorb(first)
    bodies.append("Following up")
    second = sim.reply(profile, state, agent_messages(*bodies))
    assert second.act == "incomplete"
    state.absorb(second)
    bodies.append("Any update?")
    third = sim.reply(profile, state, agent_messages(*bodies))
    assert third.act == "counteroffer"
    state.absorb(third)
    bodies.append("Can you confirm?")
    fourth = sim.reply(profile, state, agent_messages(*bodies))
    assert fourth.act == "withdraw"


def test_a_counterparty_can_decline_and_close_the_thread():
    profile = CounterpartyProfile(
        "cafe_03",
        "Declining Cafe",
        kind="cafe",
        persona="cautious_cafe",
        open_inr=15000,
        floor_inr=5000,
        ceiling_inr=15000,
        decline_round=2,
    )
    sim = ScriptedCounterparty()
    state = CounterpartyState()
    first = sim.reply(profile, state, agent_messages("Hello"))
    assert first.act == "question"
    state.absorb(first)
    second = sim.reply(profile, state, agent_messages("Hello", "Here are the details."))
    assert second.act == "reject"
    state.absorb(second)
    assert state.phase == "closed"
    assert "not able to support" in second.text.lower()


def test_a_counterparty_goes_quiet_after_its_patience_runs_out():
    profile = CounterpartyProfile(
        "cafe_04",
        "Quiet Cafe",
        kind="cafe",
        persona="cautious_cafe",
        open_inr=15000,
        floor_inr=5000,
        ceiling_inr=15000,
        max_rounds=2,
    )
    sim = ScriptedCounterparty()
    state = CounterpartyState(rounds=2)
    reply = sim.reply(profile, state, agent_messages("Hello", "Still there?"))
    assert reply.act == "no_response"
    assert reply.text == ""


def test_a_budget_vendor_flags_its_capacity_and_menu_trade_offs():
    profile = CounterpartyProfile(
        "cat_04",
        "Budget Vendor",
        kind="vendor",
        persona="budget_vendor",
        open_inr=190,
        floor_inr=170,
        ceiling_inr=200,
    )
    sim = ScriptedCounterparty()
    state = CounterpartyState()
    first = sim.reply(profile, state, agent_messages("Please quote."))
    assert first.act == "question"
    state.absorb(first)
    second = sim.reply(profile, state, agent_messages("Please quote.", "120 guests, vegetarian."))
    assert second.act == "counteroffer"
    assert "limited_menu" in second.flags
    assert "capacity_limit" in second.flags
    assert second.offer_inr == 170


def test_a_noncommittal_sponsor_keeps_the_offer_tentative():
    profile = CounterpartyProfile(
        "cafe_09",
        "Noncommittal Sponsor",
        kind="cafe",
        persona="noncommittal_sponsor",
        open_inr=12000,
        floor_inr=5000,
        ceiling_inr=18000,
        requires_internal_approval=True,
        seed=9,
    )
    sim = ScriptedCounterparty()
    state = CounterpartyState()
    bodies = ["Would you sponsor?"]
    replies = []
    for _ in range(4):
        reply = sim.reply(profile, state, agent_messages(*bodies))
        state.absorb(reply)
        replies.append(reply)
        bodies.append("Here are the audience details.")
    assert replies[0].act == "question"
    assert replies[1].act == "counteroffer"
    assert "needs_internal_approval" in replies[1].flags
    assert replies[2].act == "meeting_request"
    assert all(reply.act != "accept" for reply in replies)


def test_a_meeting_request_carries_simulated_availability():
    sim = ScriptedCounterparty()
    state = CounterpartyState(meeting_status=None)
    reply = sim.reply(
        PROFILE,
        state,
        agent_messages("Hello", "Details", "More details", "Can we meet?"),
    )
    assert reply.act == "meeting_request"
    assert reply.meeting_slots
    assert "Tuesday" in reply.meeting_slots[0]


def test_the_same_inputs_always_produce_the_same_reply():
    sim = ScriptedCounterparty()
    state = CounterpartyState()
    messages = agent_messages("Hello")
    first = sim.reply(PROFILE, state, messages)
    second = sim.reply(PROFILE, state, messages)
    assert first.to_dict() == second.to_dict()


def test_the_conversation_history_changes_the_turn():
    sim = ScriptedCounterparty()
    first = sim.reply(PROFILE, CounterpartyState(), agent_messages("Hello"))
    second = sim.reply(
        PROFILE,
        CounterpartyState(rounds=1),
        agent_messages("Hello", "Here are the details."),
    )
    assert first.text != second.text
    assert first.act == second.act == "question"


def test_the_counterparty_state_round_trips():
    state = CounterpartyState(
        phase="offer_made",
        rounds=2,
        last_act="counteroffer",
        offer_inr=15000,
        meeting_status="requested",
        meeting_slots=("Wednesday 12:00",),
        next_due_day=4,
        flags=("subject_to_deliverables",),
    )
    loaded = CounterpartyState.from_dict(state.to_dict())
    assert loaded == state


def test_a_reply_round_trips_as_data():
    reply = CounterpartyReply(
        text="We could consider Rs 15,000.",
        act="counteroffer",
        offer_inr=15000,
        deliverables=("logo",),
        questions=("deliverables",),
        meeting_slots=("Tuesday 15:00",),
        delay_days=1,
        flags=("subject_to_deliverables",),
    )
    loaded = CounterpartyReply.from_dict(reply.to_dict())
    assert loaded == reply
    assert loaded.simulated is True


# --------------------------------------------------------------------------- llm


def test_a_valid_model_reply_is_clamped_to_the_private_floor(make_client):
    client = make_client(
        json.dumps(
            {
                "text": "We can do Rs 5,000.",
                "act": "counteroffer",
                "offer_inr": 5000,
            }
        )
    )
    sim = LLMCounterparty(client=client)
    reply = sim.reply(PROFILE, CounterpartyState(), agent_messages("Hello"))
    assert reply.act == "counteroffer"
    assert reply.offer_inr == 10000
    assert "Rs 8000" not in reply.text  # floor is 10,000
    assert "Rs 10000" in reply.text


def test_a_model_offer_above_the_ceiling_is_clamped(make_client):
    client = make_client(
        json.dumps({"text": "We can do Rs 900,000.", "act": "accept", "offer_inr": 900000})
    )
    sim = LLMCounterparty(client=client)
    reply = sim.reply(PROFILE, CounterpartyState(), agent_messages("Hello"))
    assert reply.offer_inr == 30000


def test_invalid_model_json_falls_back_to_the_scripted_fixture(make_client):
    client = make_client("this is not json")
    sim = LLMCounterparty(client=client)
    state = CounterpartyState()
    reply = sim.reply(PROFILE, state, agent_messages("Hello"))
    expected = ScriptedCounterparty().reply(PROFILE, state, agent_messages("Hello"))
    assert reply.to_dict() == expected.to_dict()


def test_an_unknown_model_action_falls_back_to_the_scripted_fixture(make_client):
    client = make_client(json.dumps({"text": "Sure.", "act": "wire_money"}))
    sim = LLMCounterparty(client=client)
    reply = sim.reply(PROFILE, CounterpartyState(), agent_messages("Hello"))
    assert reply.act == "question"


def test_the_model_prompt_never_contains_the_event_budget():
    sim = LLMCounterparty(client=object())
    system = sim._system_prompt(PROFILE)
    user = sim._user_prompt(PROFILE, CounterpartyState(), agent_messages("Hello"))
    assert "987654" not in system + user
    assert "Campus Fest" not in system + user
    assert "Rs 30,000" in system  # the counterparty's own public opening is allowed
    assert "Rs 10,000" in system  # its own private floor is allowed; the event budget is not


def test_routing_keeps_unreliable_vendors_on_the_deterministic_script(make_client):
    client = make_client(json.dumps({"text": "Sure.", "act": "accept"}))
    profile = default_profiles()["vendor_unreliable"]
    sim = RoutedCounterparty(client=client)
    reply = sim.reply(profile, CounterpartyState(), agent_messages("Hello"))
    assert client.calls == []
    assert reply.act == "incomplete"


def test_routing_uses_the_model_for_a_rich_persona(make_client):
    client = make_client(
        json.dumps(
            {"text": "Could you confirm the footfall?", "act": "question"}
        )
    )
    sim = RoutedCounterparty(client=client)
    reply = sim.reply(PROFILE, CounterpartyState(), agent_messages("Hello"))
    assert len(client.calls) == 1
    assert reply.act == "question"
    assert "footfall" in reply.text.lower()


# --------------------------------------------------------------------------- operator


def make_agent(profiles=None):
    context = EventContext.from_event(EVENT)
    return OperatorAgent(
        context,
        cafes=CAFES,
        counterparties=profiles if profiles is not None else {"cafe_01": PROFILE},
    )


def contact_campus(agent):
    agent.handle("Set a Rs 50,000 target across 3 stalls.")
    agent.handle("Find 1 cafe.")
    agent.handle("Contact Campus Brew.")
    return agent.context.contacts["cafe_01"]


def test_the_rule_parser_recognises_the_reply_loop():
    context = EventContext.from_event(EVENT)
    context.contacts["cafe_01"] = Contact("cafe_01", "Campus Brew", meta=CAFES[0])

    check = rules_interpret("Check replies.", context)
    assert [intent.name for intent in check] == ["check_replies"]

    later = rules_interpret("Next day.", context)
    assert later[0].name == "check_replies"
    assert later[0].params["days"] == 1

    tell = rules_interpret("Tell Campus Brew electricity is included.", context)
    assert tell[0].name == "send_message"
    assert tell[0].params["contact_id"] == "cafe_01"
    assert tell[0].params["body"] == "electricity is included."

    pronoun = rules_interpret("Tell them electricity is included.", context)
    assert pronoun[0].params["contact_id"] is None
    assert pronoun[0].params["body"] == "electricity is included."


def test_a_counterparty_offer_stays_tentative_until_the_operator_approves_it():
    agent = make_agent()
    contact = contact_campus(agent)

    first = agent.handle("Check replies.")
    assert "question" in first.message.lower() or "footfall" in first.message.lower()

    agent.handle(
        "Tell Campus Brew the event expects 500 students over two days, with stall "
        "placement and logo visibility."
    )
    agent.handle("Check replies.")
    agent.handle("Tell Campus Brew electricity and furniture are included.")
    reply = agent.handle("Check replies.")

    summary = agent.context.plan.summary()
    assert summary.tentative_inr == 30000
    assert summary.confirmed_inr == 0
    assert "tentative, not confirmed" in reply.message.lower()
    offer = next(
        item for item in agent.context.plan.offers if item.sponsor_id == "cafe_01"
    )
    assert offer.status == "tentative"
    assert contact.status == "interested"
    assert agent.context.counterparty_states["cafe_01"]["rounds"] == 3

    reply = agent.handle("Allocate the top offer.")
    assert reply.pending["kind"] == "confirm_allocations"
    assert agent.context.plan.summary().confirmed_inr == 0

    agent.handle("Approve.")
    assert agent.context.plan.summary().confirmed_inr == 30000
    assert contact.status == "confirmed"


def test_an_interested_contact_is_not_asked_to_reply_twice():
    agent = make_agent()
    contact = contact_campus(agent)
    agent.handle("Check replies.")
    agent.handle("Tell Campus Brew here are the details.")
    agent.handle("Check replies.")
    agent.handle("Tell Campus Brew electricity is included.")
    agent.handle("Check replies.")
    assert contact.status == "interested"

    reply = agent.handle("Check replies.")

    assert "waiting for your answer" in reply.message.lower()
    assert len([m for m in contact.messages if m["role"] == "contact"]) == 3


def test_a_delayed_reply_waits_for_the_simulated_clock():
    profile = CounterpartyProfile(
        "cafe_01",
        "Campus Brew",
        kind="cafe",
        persona="unreliable_vendor",
        open_inr=30000,
        floor_inr=10000,
        ceiling_inr=30000,
        reply_delay_days=2,
        seed=1,
    )
    agent = make_agent({"cafe_01": profile})
    contact_campus(agent)

    first = agent.handle("Check replies.")
    assert "sorry, i am on site" in first.message.lower()
    assert agent.context.counterparty_states["cafe_01"]["next_due_day"] == 2

    second = agent.handle("Check replies.")
    assert "due on day 2" in second.message.lower()

    agent.handle("Next day.")
    still_waiting = agent.handle("Next day.")
    assert "which date was this for" in still_waiting.message.lower()


def test_a_counterparty_meeting_request_waits_for_approval():
    profile = CounterpartyProfile(
        "cafe_01",
        "Campus Brew",
        kind="cafe",
        persona="noncommittal_sponsor",
        open_inr=30000,
        floor_inr=10000,
        ceiling_inr=30000,
        requires_internal_approval=True,
        seed=1,
    )
    agent = make_agent({"cafe_01": profile})
    contact = contact_campus(agent)

    agent.handle("Check replies.")
    agent.handle("Tell Campus Brew the audience is 500 students over two days.")
    agent.handle("Check replies.")
    agent.handle("Tell Campus Brew the package includes a stall and logo visibility.")
    reply = agent.handle("Check replies.")

    assert "meeting" in reply.message.lower()
    assert agent.context.pending.kind == "schedule_meeting"
    assert contact.meeting is None
    assert contact.status == "meeting_requested"
    assert agent.context.plan.summary().confirmed_inr == 0

    agent.handle("Approve.")
    assert contact.meeting["status"] == "confirmed"
    assert contact.status == "meeting_scheduled"
    assert agent.context.pending is None


def test_sending_a_message_without_a_contact_asks_a_question():
    agent = make_agent()
    agent.handle("Find 1 cafe.")
    reply = agent.handle("Tell Nobody Cafe hello.")
    assert "do not know the contact" in reply.message.lower() or "which contact" in reply.message.lower()


def test_counterparty_state_survives_a_save_and_resume(tmp_path):
    agent = make_agent()
    contact_campus(agent)
    agent.handle("Check replies.")
    agent.handle("Tell Campus Brew the audience is 500 students.")

    path = tmp_path / "context.json"
    agent.context.save(str(path))
    loaded = EventContext.load(str(path))
    assert loaded.counterparty_states["cafe_01"]["rounds"] == 1

    resumed = OperatorAgent(
        loaded,
        cafes=CAFES,
        counterparties={"cafe_01": PROFILE},
    )
    reply = resumed.handle("Check replies.")
    assert "electricity" in reply.message.lower()
    assert loaded.counterparty_states["cafe_01"]["rounds"] == 2
