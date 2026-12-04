"""Part 10: cafe discovery, pitch drafting, and the sponsorship track."""
import json

import pytest

from src.agreements import build_agreement, render_agreement
from src.cafes import load_cafes, validate_cafes
from src.classifier import classify_reply
from src.discovery import explain, rank_cafes, score_cafe
from src.event_spec import load_event
from src.graph import build_graph
from src.ledger import Ledger, LedgerError
from src.persistence import open_checkpointer
from src.pitch import draft_pitch, template
from src.runner import decide, pending_payload, run_or_resume, thread_config
from src.sponsor_state import new_sponsor
from src.sponsorship import build_sponsor_graph
from src.supervisor import build_supervisor_graph, new_supervisor_state

EVENT = load_event("spec/event.json")  # 80 people, target 15,000, area north


@pytest.fixture
def cafes():
    return load_cafes("data/cafes.json")


def cafe(cafe_id="cafe_x", **overrides):
    base = {
        "cafe_id": cafe_id,
        "name": "Test Cafe",
        "area": "north",
        "footfall": 1000,
        "interests": ["students"],
        "past_sponsor": False,
        "budget_range": [10000, 20000],
    }
    return {**base, **overrides}


# ================================================================ F8: discovery

def test_the_directory_loads_all_cafes(cafes):
    assert len(cafes) == 16
    assert {c["cafe_id"] for c in cafes} == {f"cafe_{n:02d}" for n in range(1, 17)}
    assert all(c["area"] in {"north", "south", "east", "west", "central"} for c in cafes)


def test_a_duplicate_cafe_id_is_refused():
    with pytest.raises(ValueError, match="duplicate cafe_id"):
        validate_cafes([cafe("cafe_01"), cafe("cafe_01")])


def test_a_backwards_budget_range_is_refused():
    with pytest.raises(ValueError, match="budget_range"):
        validate_cafes([cafe(budget_range=[20000, 10000])])


def test_a_cafe_with_an_unknown_area_is_refused():
    with pytest.raises(ValueError, match="unknown area"):
        validate_cafes([cafe(area="moon")])


def test_a_cafe_that_cannot_reach_the_target_ranks_last(cafes):
    above = cafe("cafe_above", interests=[], past_sponsor=False, area="south", footfall=0)
    below = cafe(
        "cafe_below",
        interests=["students", "technology", "career"],
        past_sponsor=True,
        area="north",
        footfall=5000,
        budget_range=[2000, 9000],
    )

    ranked = rank_cafes(EVENT, [below, above], limit=2)

    # The below-target cafe has every soft advantage, yet cannot fund the event.
    assert [c["cafe_id"] for c in ranked] == ["cafe_above", "cafe_below"]
    assert ranked[0]["reaches_target"] is True
    assert ranked[1]["reaches_target"] is False


def test_the_top_five_are_stable_across_runs(cafes):
    first = [c["cafe_id"] for c in rank_cafes(EVENT, cafes)]
    second = [c["cafe_id"] for c in rank_cafes(EVENT, cafes)]

    assert len(first) == 5
    assert first == second


def test_the_score_names_every_component(cafes):
    scored = score_cafe(EVENT, cafes[0])

    assert set(scored["components"]) == {"interest", "area", "past_sponsor", "budget", "reach"}
    assert scored["score"] == sum(scored["components"].values())


def test_the_explanation_lists_each_component(cafes):
    lines = explain(rank_cafes(EVENT, cafes, limit=3))

    assert len(lines) == 3
    for part in ("interest=", "area=", "past_sponsor=", "budget=", "reach="):
        assert part in lines[0]


def test_a_shared_interest_raises_the_score():
    plain = cafe(interests=["food"])
    shared = cafe(interests=["students", "technology"])

    assert score_cafe(EVENT, shared)["components"]["interest"] == 8
    assert score_cafe(EVENT, shared)["score"] > score_cafe(EVENT, plain)["score"]


def test_same_area_and_past_sponsorship_raise_the_score():
    distant = cafe(area="south", past_sponsor=False)
    local = cafe(area="north", past_sponsor=True)

    local_parts = score_cafe(EVENT, local)["components"]
    distant_parts = score_cafe(EVENT, distant)["components"]

    assert local_parts["area"] == 6
    assert distant_parts["area"] == 0
    assert local_parts["past_sponsor"] == 5
    assert distant_parts["past_sponsor"] == 0


# ================================================================ F9: pitch

def test_a_good_pitch_is_returned_unchanged(make_client):
    body = "Hello Campus Brew, sponsor GDG Campus Meetup for 80 students."
    client = make_client(json.dumps({"subject": "Sponsor us", "body": body}))
    cafe_record = {"cafe_id": "cafe_01", "name": "Campus Brew", "area": "north"}

    draft = draft_pitch(EVENT, cafe_record, client=client)

    assert draft == {"subject": "Sponsor us", "body": body, "source": "llm"}
    assert len(client.calls) == 1


def test_a_pitch_missing_the_cafe_name_is_retried_once(make_client):
    cafe_record = {"cafe_id": "cafe_01", "name": "Campus Brew", "area": "north"}
    bad = "Hello, sponsor GDG Campus Meetup for 80 students."
    good = "Hello Campus Brew, sponsor GDG Campus Meetup for 80 students."
    client = make_client(
        json.dumps({"subject": "Sponsor us", "body": bad}),
        json.dumps({"subject": "Sponsor us", "body": good}),
    )

    draft = draft_pitch(EVENT, cafe_record, client=client)

    assert draft["body"] == good
    assert len(client.calls) == 2
    assert "the cafe name (Campus Brew)" in client.calls[1]["messages"][1]["content"]


def test_two_bad_pitches_fall_back_to_the_template(make_client):
    cafe_record = {"cafe_id": "cafe_01", "name": "Campus Brew", "area": "north"}
    bad = json.dumps({"subject": "Sponsor us", "body": "Please sponsor us."})
    client = make_client(bad, bad)

    draft = draft_pitch(EVENT, cafe_record, client=client)

    assert draft["source"] == "template"
    assert "Campus Brew" in draft["body"]
    assert str(EVENT["people"]) in draft["body"]
    assert len(client.calls) == 2


def test_the_template_names_the_cafe_the_audience_and_a_benefit():
    cafe_record = {"cafe_id": "cafe_01", "name": "Campus Brew", "area": "north"}

    body = template(EVENT, cafe_record)["body"]

    assert "Campus Brew" in body
    assert str(EVENT["people"]) in body
    assert "logo" in body or "stall" in body or "social media" in body

# ================================================================ F10: sponsorship

CAFE = {"cafe_id": "cafe_01", "name": "Campus Brew", "area": "north"}


def labels(*names):
    return [json.dumps({"label": name, "reason": "test"}) for name in names]


def fixed_pitch(event, cafe_record):
    return {"subject": "Sponsor us", "body": f"Hello {cafe_record['name']}, 80 students."}


class FakeCafe:
    """One queued reply per contact, in order. Records what the agent sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []

    def send(self, cafe_id, kind, body):
        self.sent.append((kind, body))

    def reply(self, cafe_id, conversation):
        return self.replies.pop(0) if self.replies else ""


def open_sponsor(tmp_path, make_client, service, *label_names, **kwargs):
    ledger = Ledger(str(tmp_path / "t.db"))
    ledger.ensure_funds(EVENT)
    graph = build_sponsor_graph(
        EVENT,
        CAFE,
        ledger=ledger,
        cafe_service=service,
        client=make_client(*labels(*label_names)),
        out_dir=str(tmp_path),
        pitcher=fixed_pitch,
        **kwargs,
    )
    return graph, ledger


def test_a_confirmed_sponsor_adds_income_and_writes_an_agreement(tmp_path, make_client):
    service = FakeCafe("We can sponsor Rs 15000.")
    graph, ledger = open_sponsor(tmp_path, make_client, service, "interested")

    state = graph.invoke(new_sponsor("cafe_01", 15000, "logo on posters"))

    assert state["status"] == "confirmed"
    assert state["committed_inr"] == 15000
    assert ledger.sponsorship_income() == 15000
    assert ledger.balance() == EVENT["budget_inr"] + 15000
    agreement = tmp_path / "agreements" / "SP-GDG-CAMPUS-MEETUP-CAFE-01.md"
    assert agreement.exists()
    assert "Rs 15000" in agreement.read_text(encoding="utf-8")
    ledger.close()


def test_a_tentative_promise_never_changes_the_balance(tmp_path):
    ledger = Ledger(str(tmp_path / "t.db"))
    ledger.ensure_funds(EVENT)

    ledger.promise_sponsorship(EVENT, "cafe_02", 5000)

    assert ledger.tentative() == 5000
    assert ledger.sponsorship_income() == 0
    assert ledger.balance() == EVENT["budget_inr"]
    ledger.close()


def test_a_low_offer_is_countered_once_then_confirmed(tmp_path, make_client):
    service = FakeCafe("We can sponsor Rs 5000.", "We can sponsor Rs 9000.")
    graph, ledger = open_sponsor(tmp_path, make_client, service, "interested", "interested")

    state = graph.invoke(new_sponsor("cafe_01", 15000, "logo on posters"))

    assert state["renegotiations"] == 1
    assert state["offer_inr"] == 9000
    assert state["status"] == "confirmed"
    assert ledger.sponsorship_income() == 9000
    assert ("counter", "Thank you for the offer. To make the event work we need Rs 15000. "
                       "Could you consider that amount?") in service.sent
    ledger.close()


def test_a_low_offer_with_no_counter_left_needs_approval_and_stays_tentative(tmp_path, make_client):
    service = FakeCafe("We can sponsor Rs 5000.")
    graph, ledger = open_sponsor(
        tmp_path, make_client, service, "interested", max_counters=0
    )

    state = graph.invoke(new_sponsor("cafe_01", 15000, "logo on posters"))

    assert state["status"] == "needs_approval"
    assert state["flags"] == ["below_minimum"]
    assert ledger.tentative() == 5000
    assert ledger.balance() == EVENT["budget_inr"]
    ledger.close()


def test_a_declined_cafe_is_dropped(tmp_path, make_client):
    service = FakeCafe("We cannot sponsor this time.")
    graph, ledger = open_sponsor(tmp_path, make_client, service, "declined")

    state = graph.invoke(new_sponsor("cafe_01", 15000, "logo on posters"))

    assert state["status"] == "declined"
    assert ledger.sponsorship_income() == 0
    ledger.close()


def test_a_silent_cafe_is_chased_twice_then_dropped(tmp_path, make_client):
    service = FakeCafe("", "", "")
    graph, ledger = open_sponsor(
        tmp_path, make_client, service, "no_response", "no_response", "no_response"
    )

    state = graph.invoke(new_sponsor("cafe_01", 15000, "logo on posters"))

    assert state["chase_count"] == 2
    assert state["status"] == "dropped"
    assert [kind for kind, _ in service.sent] == ["pitch", "chase", "chase"]
    ledger.close()


def test_wants_details_sends_the_package_then_confirms(tmp_path, make_client):
    service = FakeCafe("Please send the details.", "We can sponsor Rs 12000.")
    graph, ledger = open_sponsor(tmp_path, make_client, service, "wants_details", "interested")

    state = graph.invoke(new_sponsor("cafe_01", 15000, "logo on posters"))

    assert state["details_sent"] == 1
    assert state["status"] == "confirmed"
    assert state["committed_inr"] == 12000
    assert service.sent[1][0] == "details"
    ledger.close()


def test_a_cafe_that_never_stops_asking_for_details_is_tentative(tmp_path, make_client):
    service = FakeCafe("Please send the details.", "Please send more details.")
    graph, ledger = open_sponsor(tmp_path, make_client, service, "wants_details", "wants_details")

    state = graph.invoke(new_sponsor("cafe_01", 15000, "logo on posters"))

    assert state["status"] == "tentative"
    assert ledger.sponsorship_income() == 0
    ledger.close()


def test_confirming_the_same_sponsor_twice_is_idempotent(tmp_path):
    ledger = Ledger(str(tmp_path / "t.db"))
    ledger.ensure_funds(EVENT)

    assert ledger.confirm_sponsorship(EVENT, "cafe_01", 15000) is True
    assert ledger.confirm_sponsorship(EVENT, "cafe_01", 15000) is False
    assert ledger.sponsorship_income() == 15000

    with pytest.raises(LedgerError, match="different details"):
        ledger.confirm_sponsorship(EVENT, "cafe_01", 16000)
    ledger.close()


def test_the_agreement_renders_the_cafe_amount_and_package():
    agreement = build_agreement(EVENT, CAFE, 15000, "logo on posters")
    text = render_agreement(agreement)

    assert "Campus Brew" in text
    assert "Rs 15000" in text
    assert "logo on posters" in text
    assert "SIMULATED" in text


def test_the_sponsorship_label_set_is_used(make_client):
    client = make_client(json.dumps({"label": "interested", "reason": "offers money"}))

    result = classify_reply("We can sponsor Rs 15000.", label_set="sponsorship", client=client)

    assert result.label == "interested"
    assert "sponsorship" in client.calls[0]["messages"][0]["content"].lower()


def test_a_label_outside_the_sponsorship_set_is_retried(make_client):
    client = make_client(
        json.dumps({"label": "quote_received", "reason": "wrong set"}),
        json.dumps({"label": "interested", "reason": "offers money"}),
    )

    result = classify_reply("We can sponsor Rs 15000.", label_set="sponsorship", client=client)

    assert result.label == "interested"
    assert len(client.calls) == 2
    assert "interested" in client.calls[1]["messages"][1]["content"]


def test_catering_remains_the_default_label_set(make_client):
    client = make_client(json.dumps({"label": "quote_received", "reason": "price"}))

    result = classify_reply("Rs 260 per head", client=client)

    assert result.label == "quote_received"
    assert "vendor" in client.calls[0]["messages"][0]["content"].lower()


# ================================================================ F11: supervisor

def open_supervisor(
    tmp_path,
    make_client,
    *,
    cafe_replies=("We can sponsor Rs 15000.",),
    sponsor_labels=("interested",),
    vendor_reply="Rs 260 per head.",
    event=None,
):
    event = event or EVENT
    ledger = Ledger(str(tmp_path / "t.db"))
    ledger.ensure_funds(event)
    vendor_graph = build_graph(
        client=make_client(*labels("quote_received")),
        vendor=lambda vendor_id, kind, round_no: vendor_reply,
        event=event,
        track="catering",
    )
    cafe_record = {
        "cafe_id": "cafe_01",
        "name": "Campus Brew",
        "area": "north",
        "footfall": 1200,
        "interests": ["students", "technology", "career"],
        "past_sponsor": True,
        "budget_range": [10000, 20000],
    }
    service = FakeCafe(*cafe_replies)
    sponsor_client = make_client(*labels(*sponsor_labels))
    saver = open_checkpointer(str(tmp_path / "t.db"))
    graph = build_supervisor_graph(
        event=event,
        event_name="e",
        vendor_graph=vendor_graph,
        cafes=[cafe_record],
        cafe_service=service,
        ledger=ledger,
        sponsor_client=sponsor_client,
        out_dir=str(tmp_path),
        pitcher=fixed_pitch,
        checkpointer=saver,
    )
    config = thread_config("e", "event")
    return graph, ledger, saver, config, cafe_record


def test_the_supervisor_runs_both_tracks_and_pauses_for_one_approval(tmp_path, make_client):
    graph, ledger, saver, config, cafe_record = open_supervisor(tmp_path, make_client)

    how, state = run_or_resume(
        graph, config, new_supervisor_state(EVENT, "e", ["cat_01"], [cafe_record])
    )

    assert how == "started"
    assert len(state["results"]) == 2
    assert state["shortlists"]["catering"][0]["vendor_id"] == "cat_01"
    assert state["shortlists"]["sponsorship"][0]["cafe_id"] == "cafe_01"
    payload = pending_payload(graph, config)
    assert payload["kind"] == "event_plan"
    assert payload["options"] == ["approve", "reject"]
    assert ledger.sponsorship_income() == 15000
    saver.conn.close()
    ledger.close()


def test_approving_the_plan_confirms_a_held_sponsor_once(tmp_path, make_client):
    graph, ledger, saver, config, cafe_record = open_supervisor(
        tmp_path,
        make_client,
        cafe_replies=("We can sponsor Rs 5000.", "We can sponsor Rs 5000."),
        sponsor_labels=("interested", "interested"),
    )

    _, state = run_or_resume(
        graph, config, new_supervisor_state(EVENT, "e", ["cat_01"], [cafe_record])
    )
    assert state["shortlists"]["sponsorship"][0]["status"] == "needs_approval"
    assert ledger.tentative() == 5000
    assert ledger.sponsorship_income() == 0

    state = decide(graph, config, {"decision": "approve"})

    assert state["status"] == "approved"
    assert ledger.tentative() == 5000          # the promise is still visible
    assert ledger.sponsorship_income() == 5000  # but only the confirmation spends
    assert ledger.balance() == EVENT["budget_inr"] + 5000
    saver.conn.close()
    ledger.close()


def test_both_tracks_share_one_ledger_after_confirmation(tmp_path, make_client):
    graph, ledger, saver, config, cafe_record = open_supervisor(
        tmp_path,
        make_client,
        cafe_replies=("We can sponsor Rs 5000.", "We can sponsor Rs 5000."),
        sponsor_labels=("interested", "interested"),
    )

    _, state = run_or_resume(
        graph, config, new_supervisor_state(EVENT, "e", ["cat_01"], [cafe_record])
    )
    state = decide(graph, config, {"decision": "approve"})

    # One ledger holds the budget and the confirmed sponsorship. Catering has committed
    # nothing yet, so the confirmed balance is the starting money plus the sponsor.
    assert ledger.balance() == EVENT["budget_inr"] + 5000
    assert ledger.sponsorship_income() == 5000
    assert ledger.committed("catering") == 0
    assert state["shortlists"]["sponsorship"][0]["status"] == "confirmed"
    saver.conn.close()
    ledger.close()


def test_a_zero_sponsorship_target_skips_the_cafe_list(tmp_path, make_client):
    event = {**EVENT, "sponsorship_target_inr": 0}
    graph, ledger, saver, config, cafe_record = open_supervisor(
        tmp_path, make_client, event=event
    )

    _, state = run_or_resume(
        graph, config, new_supervisor_state(event, "e", ["cat_01"], [cafe_record])
    )

    assert state["cafe_ids"] == []
    assert state["shortlists"]["sponsorship"] == []
    assert [r["track"] for r in state["results"]] == ["catering"]
    payload = pending_payload(graph, config)
    assert payload["kind"] == "event_plan"
    assert payload["sponsorship"] == []
    saver.conn.close()
    ledger.close()


def test_resuming_a_paused_supervisor_does_not_repeat_a_track(tmp_path, make_client):
    graph, ledger, saver, config, cafe_record = open_supervisor(tmp_path, make_client)

    _, first = run_or_resume(
        graph, config, new_supervisor_state(EVENT, "e", ["cat_01"], [cafe_record])
    )
    entries_before = ledger.entries()

    # A restart sees the saved interrupt and returns it: neither track runs again, so the
    # reducer does not append the results twice and the ledger does not grow a second time.
    how, second = run_or_resume(
        graph, config, new_supervisor_state(EVENT, "e", ["cat_01"], [cafe_record])
    )

    assert how == "waiting"
    assert second["results"] == first["results"]
    assert ledger.entries() == entries_before
    assert [e["kind"] for e in ledger.entries()].count("sponsorship_confirmed") == 1
    saver.conn.close()
    ledger.close()
