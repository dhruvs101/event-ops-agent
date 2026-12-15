"""Part 19: the operator must handle real compound instructions.

These are regressions for the live workspace: one sentence may set the objective and
source both tracks, "these cafes" must never become a contact id, and caterer outreach
must be a first-class action rather than a cafe tool call.
"""
from src.operator import EventContext, OperatorAgent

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
]


def make_agent():
    return OperatorAgent(
        EventContext.from_event(EVENT),
        cafes=CAFES,
        vendors=VENDORS,
    )


def test_a_compound_brief_sets_the_objective_and_sources_both_tracks():
    agent = make_agent()
    reply = agent.handle(
        "two day campus event want dinner and 50k in sponsorships through 2 stalls"
    )

    assert [intent.name for intent in reply.intents] == [
        "update_objective",
        "discover_cafes",
        "discover_vendors",
    ]
    summary = agent.context.plan.summary()
    assert summary.target_inr == 50000
    assert summary.required_stalls == 2
    kinds = {contact.kind for contact in agent.context.contacts.values()}
    assert kinds == {"cafe", "vendor"}
    assert all(
        contact.status == "discovered" for contact in agent.context.contacts.values()
    )


def test_contacting_caterers_never_invents_a_contact_named_caterers_for_dinner():
    agent = make_agent()
    reply = agent.handle(
        "Find cafes for sponsorship and also contact caterers for dinner."
    )

    assert [intent.name for intent in reply.intents] == [
        "discover_cafes",
        "discover_vendors",
        "contact_vendor",
    ]
    assert "caterers for dinner" not in agent.context.contacts
    vendors = [
        contact for contact in agent.context.contacts.values() if contact.kind == "vendor"
    ]
    assert vendors
    assert all(contact.status == "contacted" for contact in vendors)
    assert all(len(contact.messages) == 1 for contact in vendors)
    assert "no vendor was booked" in reply.message


def test_message_these_cafes_resolves_to_the_discovered_set():
    agent = make_agent()
    agent.handle("Find 2 cafes.")

    reply = agent.handle("Message these cafes.")

    assert [(intent.name, intent.params.get("contact_id")) for intent in reply.intents] == [
        ("contact_cafe", None)
    ]
    cafes = [
        contact for contact in agent.context.contacts.values() if contact.kind == "cafe"
    ]
    assert len(cafes) == 2
    assert all(contact.status == "contacted" for contact in cafes)
    assert all(len(contact.messages) == 1 for contact in cafes)


def test_a_named_caterer_can_be_contacted_after_discovery():
    agent = make_agent()
    agent.handle("Find 2 caterers.")

    reply = agent.handle("Contact Annapurna Kitchen.")

    assert [intent.name for intent in reply.intents] == ["contact_vendor"]
    contact = agent.context.contacts["cat_02"]
    assert contact.status == "contacted"
    assert "Annapurna Kitchen" in reply.message


def test_find_cafes_and_contact_them_only_touches_cafes():
    agent = make_agent()
    reply = agent.handle("Find cafes and contact them.")

    assert [intent.name for intent in reply.intents] == [
        "discover_cafes",
        "contact_cafe",
    ]
    cafes = [
        contact for contact in agent.context.contacts.values() if contact.kind == "cafe"
    ]
    assert cafes and all(contact.status == "contacted" for contact in cafes)
    assert not any(
        contact.kind == "vendor" for contact in agent.context.contacts.values()
    )


def test_show_options_before_contacting_never_starts_outreach():
    agent = make_agent()
    reply = agent.handle("Show me options before contacting anyone.")

    assert [intent.name for intent in reply.intents] == ["discover_cafes"]
    assert all(
        contact.status == "discovered" for contact in agent.context.contacts.values()
    )
    assert all(not contact.messages for contact in agent.context.contacts.values())


def test_the_operator_runs_a_visible_plan_and_observes_each_step():
    agent = make_agent()
    events = []
    agent.handle(
        "two day campus event want dinner and 50k in sponsorships through 2 stalls",
        on_event=events.append,
    )

    names = [event["event"] for event in events]
    assert "plan_created" in names
    assert "decision_selected" in names
    assert "plan_observed" in names
    assert "plan_completed" in names
    decisions = [event for event in events if event["event"] == "decision_selected"]
    assert len(decisions) == 3
    assert decisions[0]["decision"].startswith("Set the sponsorship objective")
    assert decisions[1]["decision"].startswith("Find 5 cafe")


def test_a_floor_is_not_silently_turned_into_the_total_target():
    agent = make_agent()
    agent.handle("Set a Rs 50,000 target across 2 stalls.")

    reply = agent.handle("Don't accept less than Rs 15,000 for the main stall.")

    assert [intent.name for intent in reply.intents] == ["clarify"]
    assert agent.context.plan.objective.target_inr == 50000
    assert agent.context.plan.objective.required_stalls == 2


def test_a_conditional_stop_is_not_treated_as_approval():
    agent = make_agent()
    agent.handle("Set a Rs 50,000 target across 2 stalls.")
    agent.context.pending = None

    reply = agent.handle(
        "Stop sourcing once three approved sponsors are secured. Do not confirm anyone."
    )

    assert [intent.name for intent in reply.intents] != ["approve"]
    assert agent.context.plan.summary().confirmed_inr == 0
    assert agent.context.pending is None
