"""Part 10: cafe discovery, pitch drafting, and the sponsorship track."""
import json

import pytest

from src.cafes import load_cafes, validate_cafes
from src.discovery import explain, rank_cafes, score_cafe
from src.event_spec import load_event
from src.pitch import draft_pitch, template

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
