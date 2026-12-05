"""Part 14: rejection as a targeted revision, with plan versions and re-approval."""
import copy

import pytest

from src.objective import plan_from_event
from src.revisions import PlanReview, RevisionError

EVENT = {
    "name": "Campus Fest",
    "people": 80,
    "budget_inr": 40000,
    "budget_shares": {"catering": 0.55, "decor_goodies": 0.30, "reserve": 0.15},
    "sponsorship_target_inr": 50000,
    "sponsorship_min_inr": 12000,
    "sponsorship_required_stalls": 3,
    "sponsorship_slot_minimums": {"slot_1": 20000},
}

Q1 = {"vendor_id": "cat_01", "price_per_head": 250, "advance_pct": 20, "status": "quoted"}
Q2 = {"vendor_id": "cat_02", "price_per_head": 239, "advance_pct": 25, "status": "quoted"}
Q3 = {"vendor_id": "cat_03", "price_per_head": 290, "advance_pct": 30, "status": "quoted"}
Q4 = {"vendor_id": "cat_04", "price_per_head": 245, "advance_pct": 18, "status": "quoted"}
Q5 = {"vendor_id": "cat_05", "price_per_head": 270, "advance_pct": 20, "status": "quoted"}

SPONSORS = [
    {"cafe_id": "cafe_1", "offer_inr": 15000, "status": "needs_approval"},
    {"cafe_id": "cafe_2", "offer_inr": 20000, "status": "confirmed"},
]


def make_review(**overrides):
    values = {
        "event": EVENT,
        "catering": [Q1, Q2],
        "sponsorship": SPONSORS,
        "catering_pool": [Q1, Q2, Q3, Q4, Q5],
    }
    values.update(overrides)
    return PlanReview(**values)


def test_a_new_review_starts_awaiting_approval_at_version_one():
    review = make_review()
    assert review.status == "awaiting_approval"
    assert review.current.version == 1
    assert review.current.status == "awaiting_approval"
    assert [quote["vendor_id"] for quote in review.current.catering] == ["cat_01", "cat_02"]


def test_rejecting_records_a_change_request_instead_of_ending_the_plan():
    review = make_review()
    request = review.request_changes("This caterer is too expensive.", track="catering")

    assert request.reason == "This caterer is too expensive."
    assert review.status == "changes_requested"
    assert review.current.status == "changes_requested"
    assert review.current.version == 1


def test_revision_creates_a_new_version_and_supersedes_the_rejected_one():
    review = make_review()
    review.request_changes("Too expensive", track="catering")
    version = review.revise()

    assert version.version == 2
    assert version.supersedes == 1
    assert version.reason == "Too expensive"
    assert review.status == "awaiting_approval"
    assert review.current is version
    assert review.versions[0].status == "superseded"
    assert "reason: Too expensive" in version.changes


def test_a_catering_revision_leaves_sponsorship_and_its_objective_untouched():
    plan = plan_from_event(EVENT)
    plan.add_offer("o20", "cafe_1", 20000)
    plan.add_offer("o17", "cafe_2", 17000)
    plan.propose()
    plan.approve("o20")
    plan.confirm("o20", "slot_1")
    review = make_review(sponsorship_plan=plan)
    sponsors_before = copy.deepcopy(review.sponsorship)
    summary_before = review.current.objective_summary

    review.request_changes("Find a cheaper caterer", track="catering")
    version = review.revise()

    assert list(version.sponsorship) == sponsors_before
    assert version.objective_summary == summary_before
    assert "sponsorship: unchanged" in version.changes


def test_excluding_a_vendor_rebuilds_only_the_catering_shortlist():
    review = make_review()
    review.request_changes(
        "Exclude the expensive option",
        track="catering",
        exclude_vendor_ids=("cat_01",),
    )
    version = review.revise()

    ids = [quote["vendor_id"] for quote in version.catering]
    assert "cat_01" not in ids
    assert ids == ["cat_02", "cat_04", "cat_05"]
    assert "catering: excluded cat_01" in version.changes


def test_raising_the_advance_limit_re_admits_a_previously_blocked_quote():
    review = make_review()
    review.request_changes("Keep advances at 15%", track="catering", max_advance_pct=15)
    strict = review.revise()
    assert strict.catering == ()

    review.request_changes(
        "You may raise the advance limit to 20%.",
        track="catering",
        max_advance_pct=20,
    )
    relaxed = review.revise()

    ids = [quote["vendor_id"] for quote in relaxed.catering]
    assert ids == ["cat_04", "cat_01", "cat_05"]
    assert "catering: advance limit now 20%" in relaxed.changes


def test_the_catering_budget_is_preserved_by_default():
    review = make_review()
    review.request_changes("Find cheaper alternatives", track="catering")
    version = review.revise()

    assert all(quote["price_per_head"] * EVENT["people"] <= 22000 for quote in version.catering)
    assert "cat_03" not in [quote["vendor_id"] for quote in version.catering]
    assert "catering: budget preserved at Rs 22000" in version.changes


def test_new_alternative_quotes_are_merged_into_the_revision():
    review = make_review()
    review.request_changes(
        "Find alternatives",
        track="catering",
        exclude_vendor_ids=("cat_01",),
        new_quotes=(
            {
                "vendor_id": "cat_09",
                "price_per_head": 225,
                "advance_pct": 10,
                "status": "quoted",
            },
        ),
    )
    version = review.revise()

    ids = [quote["vendor_id"] for quote in version.catering]
    assert ids[0] == "cat_09"
    assert "catering: added 1 alternative(s)" in version.changes


def test_a_sponsorship_revision_updates_the_objective_and_keeps_catering():
    plan = plan_from_event(EVENT)
    plan.add_offer("o20", "cafe_1", 20000)
    plan.add_offer("o17", "cafe_2", 17000)
    plan.add_offer("o13", "cafe_3", 13000)
    plan.propose()
    plan.approve("o20")
    plan.confirm("o20", "slot_1")
    review = make_review(sponsorship_plan=plan)
    catering_before = copy.deepcopy(review.catering)

    review.request_changes(
        "Lower the sponsorship target",
        track="sponsorship",
        objective_changes={"target_inr": 45000},
    )
    version = review.revise()

    assert version.objective_summary["target_inr"] == 45000
    assert version.objective_summary["confirmed_inr"] == 20000
    assert version.objective_summary["shortfall_inr"] == 25000
    assert list(version.catering) == catering_before
    assert "sponsorship: objective updated (target_inr=45000)" in version.changes


def test_added_alternatives_persist_into_the_next_revision():
    review = make_review()
    review.request_changes(
        "Find alternatives",
        track="catering",
        new_quotes=(
            {
                "vendor_id": "cat_09",
                "price_per_head": 225,
                "advance_pct": 10,
                "status": "quoted",
            },
        ),
    )
    review.revise()
    review.request_changes("Remove cat_02", track="catering", exclude_vendor_ids=("cat_02",))
    version = review.revise()

    ids = [quote["vendor_id"] for quote in version.catering]
    assert "cat_09" in ids
    assert "cat_02" not in ids


def test_approving_then_revising_invalidates_the_old_approval():
    review = make_review()
    review.request_changes("Too expensive", track="catering")
    review.revise()
    review.approve()
    approved = review.current
    assert approved.approved is True

    review.request_changes("Still too expensive", track="catering", exclude_vendor_ids=("cat_02",))
    version = review.revise()

    assert review.versions[-2].approved is False
    assert "version 2 approval is no longer valid" in version.changes


def test_commit_returns_side_effect_refs_once():
    review = make_review()
    review.approve()

    refs = review.commit()
    assert refs == ["book:cat_01", "book:cat_02", "confirm:cafe_1", "confirm:cafe_2"]
    assert review.status == "committed"
    assert review.current.committed is True
    assert review.commit() == []
    assert sum(1 for entry in review.history if entry["action"] == "plan_committed") == 1


def test_commit_requires_approval():
    review = make_review()
    with pytest.raises(RevisionError):
        review.commit()


def test_a_committed_plan_can_no_longer_be_revised_or_cancelled():
    review = make_review()
    review.approve()
    review.commit()

    with pytest.raises(RevisionError):
        review.request_changes("Change it again", track="catering")
    with pytest.raises(RevisionError):
        review.cancel("too late")


def test_cancelling_ends_the_plan_cleanly():
    review = make_review()
    review.cancel("The event moved.")
    assert review.status == "cancelled"
    assert review.current.status == "cancelled"
    with pytest.raises(RevisionError):
        review.request_changes("Revive it", track="catering")


def test_invalid_revision_requests_are_refused():
    review = make_review()
    with pytest.raises(RevisionError):
        review.request_changes("", track="catering")
    with pytest.raises(RevisionError):
        review.request_changes("Change decor", track="decor")
    with pytest.raises(RevisionError):
        review.revise()
    review.approve()
    with pytest.raises(RevisionError):
        review.revise()


def test_the_change_log_keeps_every_version_and_its_reason():
    review = make_review()
    review.request_changes("First pass was too expensive", track="catering")
    review.revise()
    review.request_changes("Second pass missed a sponsor", track="sponsorship")
    review.revise()

    log = review.change_log()
    assert [entry["version"] for entry in log] == [1, 2, 3]
    assert log[0]["status"] == "superseded"
    assert log[1]["reason"] == "First pass was too expensive"
    assert log[2]["reason"] == "Second pass missed a sponsor"
    assert log[2]["supersedes"] == 2
