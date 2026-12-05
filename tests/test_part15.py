"""Part 15: the Operator Agent, persistent event context and approval routing."""
import json

import pytest

from src.objective import ObjectiveError
from src.operator import (
    Contact,
    EventContext,
    OperatorAgent,
    extract_amount,
    extract_stalls,
    normalise,
    rules_interpret,
)
from src.revisions import PlanReview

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
        "past_sponsor": True,
        "budget_range": [10000, 30000],
    },
    {
        "cafe_id": "cafe_02",
        "name": "The Study Hall",
        "area": "north",
        "footfall": 900,
        "interests": ["students", "career"],
        "past_sponsor": False,
        "budget_range": [5000, 20000],
    },
    {
        "cafe_id": "cafe_03",
        "name": "Byte & Bean",
        "area": "central",
        "footfall": 1500,
        "interests": ["technology", "coffee", "students"],
        "past_sponsor": True,
        "budget_range": [12000, 25000],
    },
    {
        "cafe_id": "cafe_04",
        "name": "Green Leaf Cafe",
        "area": "south",
        "footfall": 700,
        "interests": ["sustainability", "food", "students"],
        "past_sponsor": False,
        "budget_range": [4000, 9000],
    },
    {
        "cafe_id": "cafe_05",
        "name": "Roast & Rally",
        "area": "north",
        "footfall": 1100,
        "interests": ["students", "sports"],
        "past_sponsor": True,
        "budget_range": [8000, 18000],
    },
    {
        "cafe_id": "cafe_06",
        "name": "Pixel Cafe",
        "area": "east",
        "footfall": 1000,
        "interests": ["technology", "students"],
        "past_sponsor": True,
        "budget_range": [10000, 22000],
    },
]

VENDORS = [
    {
        "vendor_id": "cat_01",
        "name": "Spice Route Caterers",
        "track": "catering",
        "temperament": "friendly",
        "price_per_head": 200,
        "advance_pct": 20,
        "reply_after_rounds": 0,
    },
    {
        "vendor_id": "cat_02",
        "name": "Annapurna Kitchen",
        "track": "catering",
        "temperament": "slow",
        "price_per_head": 190,
        "advance_pct": 25,
        "reply_after_rounds": 2,
    },
    {
        "vendor_id": "cat_03",
        "name": "Sharma & Sons",
        "track": "catering",
        "temperament": "vague",
        "price_per_head": 210,
        "advance_pct": 30,
        "reply_after_rounds": 1,
    },
    {
        "vendor_id": "cat_04",
        "name": "QuickBite Events",
        "track": "catering",
        "temperament": "pushy_advance",
        "price_per_head": 195,
        "advance_pct": 18,
        "reply_after_rounds": 0,
    },
    {
        "vendor_id": "cat_05",
        "name": "Flavours of Jaipur",
        "track": "catering",
        "temperament": "flaky",
        "price_per_head": 205,
        "advance_pct": 20,
        "reply_after_rounds": 0,
    },
]


def make_agent(**kwargs):
    context = EventContext.from_event(EVENT)
    return OperatorAgent(context, cafes=CAFES, vendors=VENDORS, **kwargs)


def add_offers(agent):
    plan = agent.context.plan
    plan.add_offer("o20", "cafe_01", 20000)
    plan.add_offer("o17", "cafe_02", 17000, status="tentative")


def first_contact(agent):
    return next(iter(agent.context.contacts.values()))


# --------------------------------------------------------------------------- parsing

def test_the_rule_parser_reads_money_and_stalls_without_multiplying_them():
    text = normalise("I need Rs 50,000 in sponsorships through three stalls")
    assert extract_amount(text) == 50000
    assert extract_stalls(text) == 3

    context = EventContext.from_event(EVENT)
    intents = rules_interpret(
        "I need Rs 50,000 in sponsorships through three stalls. Find cafes.",
        context,
    )
    assert [intent.name for intent in intents] == ["update_objective", "discover_cafes"]
    assert intents[0].params["amount_inr"] == 50000
    assert intents[0].params["stalls"] == 3
    assert intents[0].params["equal"] is False


def test_the_word_not_each_does_not_switch_to_equal_allocation():
    context = EventContext.from_event(EVENT)
    intents = rules_interpret(
        "The total target is Rs 50,000 across 3 stalls, not Rs 50,000 each.",
        context,
    )
    assert intents[0].name == "update_objective"
    assert intents[0].params["equal"] is False


# --------------------------------------------------------------------------- objective

def test_the_spec_instruction_sets_one_target_and_discovers_candidates():
    agent = make_agent()
    reply = agent.handle(
        "I need Rs 50,000 in sponsorships through three stalls. Find cafes and local "
        "brands. The total target is Rs 50,000, not Rs 50,000 each. Don't confirm anyone "
        "without showing me the final allocation."
    )

    assert [intent.name for intent in reply.intents] == [
        "update_objective",
        "discover_cafes",
    ]
    summary = agent.context.plan.summary()
    assert summary.target_inr == 50000
    assert summary.required_stalls == 3
    assert summary.confirmed_inr == 0
    assert summary.shortfall_inr == 50000
    assert "not that amount per stall" in reply.message
    assert len(agent.context.contacts) == 5
    assert all(contact.status == "discovered" for contact in agent.context.contacts.values())


def test_follow_up_instructions_keep_the_same_context():
    agent = make_agent()
    agent.handle("Set a Rs 50,000 target across 3 stalls.")
    plan = agent.context.plan
    agent.handle("Find 4 cafes.")
    contacts = set(agent.context.contacts)

    agent.handle("Lower the target to Rs 45,000.")

    assert agent.context.plan is plan
    assert plan.objective.target_inr == 45000
    assert plan.objective.required_stalls == 3
    assert set(agent.context.contacts) == contacts
    assert any(entry["action"] == "update_objective" for entry in agent.context.activity)


def test_discovery_without_a_target_still_works_but_says_so():
    agent = make_agent()
    reply = agent.handle("Find 3 cafes.")
    assert "No target is set" in reply.message
    assert len(agent.context.contacts) == 3


def test_equal_allocation_is_only_used_when_explicitly_requested():
    agent = make_agent()
    agent.handle("Set a target of Rs 45,000 across 3 stalls, equally.")
    objective = agent.context.plan.objective
    assert objective.allocation_mode == "equal"
    assert objective.per_stall_target_inr == 15000
    assert [slot.min_inr for slot in agent.context.plan.slots] == [15000, 15000, 15000]

    reply = agent.handle("Set a target of Rs 50,000 across 3 stalls, equally.")
    assert "does not divide evenly" in reply.message
    assert agent.context.plan.objective.target_inr == 45000


# --------------------------------------------------------------------------- approval

def test_an_allocation_is_reserved_but_not_confirmed_until_approved():
    agent = make_agent()
    agent.context.plan.revise_objective(target_inr=50000, required_stalls=3)
    add_offers(agent)

    reply = agent.handle("Allocate the top offer to the premium slot.")
    assert reply.pending["kind"] == "confirm_allocations"
    summary = agent.context.plan.summary()
    assert summary.confirmed_inr == 0
    assert summary.approved_inr == 20000
    slot = next(item for item in agent.context.plan.slots if item.slot_id == "slot_1")
    assert slot.status == "reserved"

    reply = agent.handle("Approve.")
    summary = agent.context.plan.summary()
    assert summary.confirmed_inr == 20000
    assert summary.tentative_inr == 17000
    assert summary.shortfall_inr == 30000
    assert agent.context.pending is None
    assert "shortfall Rs 30,000" in reply.message


def test_rejecting_an_allocation_releases_the_slot_and_confirms_nothing():
    agent = make_agent()
    agent.context.plan.revise_objective(target_inr=50000, required_stalls=3)
    add_offers(agent)
    agent.handle("Allocate the top offer.")

    reply = agent.handle("Reject it.")

    assert agent.context.pending is None
    assert agent.context.plan.summary().confirmed_inr == 0
    slot = next(item for item in agent.context.plan.slots if item.slot_id == "slot_1")
    assert slot.status == "open"
    assert "nothing was confirmed" in reply.message.lower()
    assert "nothing is awaiting approval" in agent.handle("Approve.").message.lower()


def test_approving_twice_confirms_only_once():
    agent = make_agent()
    agent.context.plan.revise_objective(target_inr=50000, required_stalls=3)
    add_offers(agent)
    agent.handle("Allocate the top offer.")
    agent.handle("Approve.")

    reply = agent.handle("Approve.")

    assert "nothing is awaiting approval" in reply.message.lower()
    assert agent.context.plan.summary().confirmed_inr == 20000
    assert sum(
        1 for entry in agent.context.activity if entry["action"] == "approve" and entry["ok"]
    ) == 1


def test_a_filled_slot_cannot_be_double_booked():
    agent = make_agent()
    agent.context.plan.revise_objective(target_inr=50000, required_stalls=3)
    agent.context.plan.add_offer("o20", "cafe_01", 20000)
    agent.context.plan.add_offer("o30", "cafe_02", 30000)

    agent.handle("Allocate the top offer to the premium slot.")
    agent.handle("Approve.")
    reply = agent.handle("Allocate o20 to slot_1.")

    assert "proposed for slot_2" in reply.message or "No open slot" in reply.message
    assert agent.context.plan.summary().confirmed_inr == 30000


# --------------------------------------------------------------------------- revision

def make_review():
    quotes = [
        {"vendor_id": "cat_01", "price_per_head": 200, "advance_pct": 20, "status": "quoted"},
        {"vendor_id": "cat_02", "price_per_head": 190, "advance_pct": 25, "status": "quoted"},
        {"vendor_id": "cat_03", "price_per_head": 210, "advance_pct": 30, "status": "quoted"},
        {"vendor_id": "cat_04", "price_per_head": 195, "advance_pct": 18, "status": "quoted"},
        {"vendor_id": "cat_05", "price_per_head": 205, "advance_pct": 20, "status": "quoted"},
    ]
    return PlanReview(
        event=EVENT,
        catering=quotes[:2],
        sponsorship=[],
        catering_pool=quotes,
    )


def test_a_rejection_becomes_a_revision_and_keeps_the_old_version():
    review = make_review()
    context = EventContext.from_event(EVENT, review=review)
    agent = OperatorAgent(context, cafes=CAFES, vendors=VENDORS)

    reply = agent.handle(
        "This caterer is too expensive. Find alternatives. You may raise the advance "
        "limit to 20%, but do not change the total catering budget."
    )

    assert "Revision v2" in reply.message
    assert review.current.version == 2
    assert review.versions[0].status == "superseded"
    assert "too expensive" in review.current.reason.lower()
    assert "catering: advance limit now 20%" in review.current.changes
    assert agent.context.pending.kind == "plan_version"
    assert agent.context.status == "awaiting_approval"
    assert [quote["vendor_id"] for quote in review.current.catering] == [
        "cat_04",
        "cat_01",
        "cat_05",
    ]


def test_a_revision_that_would_drop_a_reserved_slot_asks_instead_of_crashing():
    context = EventContext.from_event(EVENT)
    context.plan.revise_objective(target_inr=50000, required_stalls=3)
    context.plan.add_offer("o30", "cafe_01", 30000)
    context.plan.add_offer("o25", "cafe_02", 25000)
    context.plan.add_offer("o20", "cafe_03", 20000)
    context.plan.propose()
    context.plan.approve("o20")
    agent = OperatorAgent(context, cafes=CAFES, vendors=VENDORS)

    reply = agent.handle("Revise the plan to 2 stalls.")

    assert "cannot be built yet" in reply.message
    assert context.review.status == "changes_requested"
    assert context.plan.objective.required_stalls == 3
    assert context.plan.summary().confirmed_inr == 0


def test_approving_the_revised_plan_commits_once():
    review = make_review()
    context = EventContext.from_event(EVENT, review=review)
    agent = OperatorAgent(context, cafes=CAFES, vendors=VENDORS)
    agent.handle(
        "This caterer is too expensive. Find alternatives. You may raise the advance "
        "limit to 20%."
    )

    reply = agent.handle("Approve the revision.")
    assert review.status == "committed"
    assert review.current.version == 2
    assert agent.context.pending is None
    assert "Committed" in reply.message

    reply = agent.handle("Approve.")
    assert "nothing is awaiting approval" in reply.message.lower()
    assert sum(1 for entry in review.history if entry["action"] == "plan_committed") == 1


# --------------------------------------------------------------------------- contacts

def test_outreach_is_simulated_and_the_conversation_persists():
    agent = make_agent()
    agent.handle("I need Rs 50,000 through 3 stalls.")
    agent.handle("Find 3 cafes.")
    name = first_contact(agent).name

    reply = agent.handle(f"Contact {name}.")
    contact = first_contact(agent)
    assert contact.status == "contacted"
    assert len(contact.messages) == 1
    assert contact.messages[0]["role"] == "agent"
    assert contact.messages[0]["simulated"] is True
    assert "no message left this machine" in reply.message.lower()

    reply = agent.handle(f"Show the conversation with {name}.")
    assert "Conversation with" in reply.message
    assert name in reply.message
    assert len(contact.messages) == 1


def test_an_unknown_contact_gets_a_clarifying_question():
    agent = make_agent()
    agent.handle("Find 2 cafes.")

    reply = agent.handle("Contact Nobody Cafe.")

    assert "I do not know the contact" in reply.message
    assert all(contact.status == "discovered" for contact in agent.context.contacts.values())


def test_a_meeting_is_proposed_and_only_confirmed_on_approval():
    agent = make_agent()
    agent.handle("I need Rs 50,000 through 3 stalls.")
    agent.handle("Find 3 cafes.")
    name = first_contact(agent).name
    agent.handle(f"Contact {name}.")

    reply = agent.handle(f"Schedule a meeting with {name}.")
    assert reply.pending["kind"] == "schedule_meeting"
    contact = first_contact(agent)
    assert contact.meeting is None
    assert contact.status == "meeting_requested"

    reply = agent.handle("Approve.")
    assert contact.meeting["status"] == "confirmed"
    assert contact.status == "meeting_scheduled"
    assert "no calendar was touched" in reply.message.lower()


# --------------------------------------------------------------------------- llm

def test_a_valid_model_intent_is_used(make_client):
    payload = json.dumps(
        {
            "intents": [
                {"name": "update_objective", "amount_inr": 50000, "stalls": 3},
                {"name": "discover_cafes", "limit": 2},
            ]
        }
    )
    client = make_client(payload)
    agent = make_agent(client=client)

    reply = agent.handle("make it happen")

    assert [intent.source for intent in reply.intents] == ["llm", "llm"]
    assert agent.context.plan.objective.target_inr == 50000
    assert agent.context.plan.objective.required_stalls == 3
    assert len(agent.context.contacts) == 2


def test_an_invalid_model_answer_falls_back_to_the_rules(make_client):
    client = make_client('{"intents": [{"name": "wire_money"}]}')
    agent = make_agent(client=client)

    reply = agent.handle("show status")

    assert reply.intents[0].name == "get_status"
    assert reply.intents[0].source == "rules"


# --------------------------------------------------------------------------- persistence

def test_the_context_round_trips_and_resumes_with_a_follow_up(tmp_path):
    agent = make_agent()
    agent.handle("Set a Rs 50,000 target across 3 stalls.")
    agent.handle("Find 3 cafes.")
    contact = first_contact(agent)
    agent.handle(f"Contact {contact.name}.")
    agent.context.plan.add_offer("o20", contact.contact_id, 20000)
    agent.handle("Allocate the top offer.")
    assert agent.context.pending is not None

    path = tmp_path / "context.json"
    agent.context.save(str(path))
    loaded = EventContext.load(str(path))

    assert loaded.plan.summary() == agent.context.plan.summary()
    assert loaded.pending.kind == "confirm_allocations"
    assert loaded.contacts[contact.contact_id].messages == contact.messages
    assert len(loaded.tool_calls) == len(agent.context.tool_calls)

    resumed = OperatorAgent(loaded, cafes=CAFES, vendors=VENDORS)
    reply = resumed.handle("Approve.")

    assert loaded.plan.summary().confirmed_inr == 20000
    assert "shortfall" in reply.message.lower()
    assert loaded.pending is None


def test_a_review_round_trips_with_its_versions_and_request(tmp_path):
    review = make_review()
    context = EventContext.from_event(EVENT, review=review)
    agent = OperatorAgent(context, cafes=CAFES, vendors=VENDORS)
    agent.handle(
        "This caterer is too expensive. Find alternatives. You may raise the advance "
        "limit to 20%."
    )

    path = tmp_path / "review.json"
    context.save(str(path))
    loaded = EventContext.load(str(path))

    assert loaded.review.current.version == 2
    assert loaded.review.request is None
    assert loaded.review.current.reason == review.current.reason
    assert loaded.review.versions[0].status == "superseded"
    assert loaded.review.sponsorship_plan is loaded.plan
    assert loaded.pending.kind == "plan_version"

    resumed = OperatorAgent(loaded, cafes=CAFES, vendors=VENDORS)
    resumed.handle("Approve.")
    assert loaded.review.status == "committed"
