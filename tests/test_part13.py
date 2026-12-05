"""Part 13: the sponsorship objective, stall slots and allocation model.

These tests mirror the V2 acceptance scenarios: one target across three stalls,
offers that stay potential until approved, confirmed-versus-tentative totals, a
shortfall that survives filled slots, withdrawals, and idempotent allocation.
"""
import pytest

from src.objective import (
    ObjectiveError,
    SponsorshipObjective,
    plan_from_event,
)

EVENT = {
    "name": "Campus Fest",
    "budget_inr": 200000,
    "sponsorship_target_inr": 50000,
    "sponsorship_min_inr": 12000,
    "sponsorship_required_stalls": 3,
    "sponsorship_slot_minimums": {"slot_1": 20000},
}


def make_plan(**overrides):
    return plan_from_event({**EVENT, **overrides})


def confirmed_offer(plan, offer_id, slot_id):
    plan.approve(offer_id)
    return plan.confirm(offer_id, slot_id)


def test_a_target_across_three_stalls_is_one_target_and_three_slots():
    plan = make_plan()
    summary = plan.summary()

    assert plan.objective.target_inr == 50000
    assert plan.objective.required_stalls == 3
    assert [slot.slot_id for slot in plan.slots] == ["slot_1", "slot_2", "slot_3"]
    assert plan.slots[0].package_type == "premium"
    assert plan.slots[0].min_inr == 20000
    assert [slot.min_inr for slot in plan.slots[1:]] == [12000, 12000]

    # The target is not multiplied by the number of stalls.
    assert summary.target_inr == 50000
    assert summary.required_stalls == 3
    assert summary.shortfall_inr == 50000


def test_offers_stay_potential_until_confirmed_and_are_not_multiplied():
    plan = make_plan()
    plan.add_offer("o20", "cafe_north", 20000)
    plan.add_offer("o17", "cafe_bloom", 17000)
    plan.add_offer("o13", "brand_c", 13000)

    allocations = plan.propose()
    assert {allocation.slot_id: allocation.offer_id for allocation in allocations} == {
        "slot_1": "o20",
        "slot_2": "o17",
        "slot_3": "o13",
    }

    summary = plan.summary()
    assert summary.potential_inr == 50000
    assert summary.tentative_inr == 0
    assert summary.approved_inr == 0
    assert summary.confirmed_inr == 0
    assert summary.shortfall_inr == 50000
    assert summary.slots_filled == 0
    assert summary.next_action == "find_more_sponsors"


def test_two_confirmed_sponsors_leave_a_tentative_offer_one_slot_and_a_shortfall():
    plan = make_plan()
    plan.add_offer("o20", "cafe_north", 20000)
    plan.add_offer("o17", "cafe_bloom", 17000, status="tentative")
    plan.add_offer("o13", "brand_c", 13000)
    plan.propose()

    confirmed_offer(plan, "o20", "slot_1")
    confirmed_offer(plan, "o13", "slot_3")

    summary = plan.summary()
    assert summary.confirmed_inr == 33000
    assert summary.tentative_inr == 17000
    assert summary.shortfall_inr == 17000
    assert summary.slots_filled == 2
    assert summary.remaining_capacity == 1
    assert summary.slot_status == "partial"
    assert summary.next_action == "find_more_sponsors"


def test_three_filled_stalls_can_still_leave_a_revenue_shortfall():
    plan = make_plan(sponsorship_slot_minimums={})
    for index in (1, 2, 3):
        plan.add_offer(f"o{index}", f"sponsor_{index}", 15000)
    plan.propose()
    for index in (1, 2, 3):
        confirmed_offer(plan, f"o{index}", f"slot_{index}")

    summary = plan.summary()
    assert summary.confirmed_inr == 45000
    assert summary.shortfall_inr == 5000
    assert summary.slots_filled == 3
    assert summary.slot_status == "filled"
    assert summary.revenue_status == "short"
    assert summary.next_action == "ask_raise_value_or_revise_target"


def test_reaching_the_target_with_fewer_slots_asks_before_sourcing_more():
    plan = make_plan()
    plan.add_offer("o50", "one_big_sponsor", 50000)
    plan.propose()
    confirmed_offer(plan, "o50", "slot_1")

    summary = plan.summary()
    assert summary.confirmed_inr == 50000
    assert summary.shortfall_inr == 0
    assert summary.revenue_status == "met"
    assert summary.slots_filled == 1
    assert summary.slot_status == "partial"
    assert summary.next_action == "ask_keep_sourcing_or_stop"


def test_withdrawing_a_confirmed_sponsor_reopens_the_slot_and_removes_the_income():
    plan = make_plan()
    plan.add_offer("o20", "cafe_north", 20000)
    plan.add_offer("o17", "cafe_bloom", 17000)
    plan.add_offer("o13", "brand_c", 13000)
    plan.propose()
    for offer_id, slot_id in (("o20", "slot_1"), ("o17", "slot_2"), ("o13", "slot_3")):
        confirmed_offer(plan, offer_id, slot_id)
    assert plan.summary().confirmed_inr == 50000

    plan.withdraw("o17")

    summary = plan.summary()
    assert summary.confirmed_inr == 33000
    assert summary.shortfall_inr == 17000
    assert summary.slots_filled == 2
    slot = next(item for item in plan.slots if item.slot_id == "slot_2")
    assert slot.status == "open"
    assert slot.offer_id is None
    assert plan.offers[1].status == "withdrawn"
    assert any(entry["action"] == "offer_withdrawn" for entry in plan.history)


def test_changing_the_target_keeps_offers_and_history():
    plan = make_plan()
    plan.add_offer("o20", "cafe_north", 20000)
    plan.add_offer("o17", "cafe_bloom", 17000)
    plan.add_offer("o13", "brand_c", 13000)
    plan.propose()
    for offer_id, slot_id in (("o20", "slot_1"), ("o17", "slot_2"), ("o13", "slot_3")):
        confirmed_offer(plan, offer_id, slot_id)

    plan.revise_objective(target_inr=45000)

    summary = plan.summary()
    assert plan.objective.target_inr == 45000
    assert plan.objective.required_stalls == 3
    assert summary.confirmed_inr == 50000
    assert summary.shortfall_inr == 0
    assert summary.revenue_status == "met"
    assert len(plan.offers) == 3
    assert any(entry["action"] == "objective_revised" for entry in plan.history)


def test_confirmed_allocations_cannot_be_double_booked():
    plan = make_plan()
    plan.add_offer("o20", "cafe_north", 20000)
    plan.add_offer("o30", "brand_c", 30000)
    plan.propose()
    confirmed_offer(plan, "o30", "slot_1")
    confirmed_offer(plan, "o20", "slot_2")

    with pytest.raises(ObjectiveError):
        plan.confirm("o20", "slot_1")

    plan.add_offer("o40", "late_sponsor", 40000)
    with pytest.raises(ObjectiveError):
        plan.confirm("o40", "slot_1")


def test_confirming_the_same_offer_twice_is_idempotent():
    plan = make_plan()
    plan.add_offer("o20", "cafe_north", 20000)
    plan.propose()
    first = confirmed_offer(plan, "o20", "slot_1")
    allocations = len(plan.allocations)

    second = plan.confirm("o20", "slot_1")

    assert second.allocation_id == first.allocation_id
    assert len(plan.allocations) == allocations
    assert plan.summary().confirmed_inr == 20000


def test_the_premium_slot_rejects_an_offer_below_its_minimum():
    plan = make_plan()
    plan.add_offer("o17", "cafe_bloom", 17000)
    plan.add_offer("o13", "brand_c", 13000)

    allocations = plan.propose()
    assert {allocation.slot_id: allocation.offer_id for allocation in allocations} == {
        "slot_2": "o17",
        "slot_3": "o13",
    }
    premium = next(slot for slot in plan.slots if slot.slot_id == "slot_1")
    assert premium.status == "open"

    with pytest.raises(ObjectiveError):
        plan.confirm("o17", "slot_1")


def test_equal_allocation_is_only_used_when_explicitly_requested():
    flexible = make_plan()
    assert flexible.objective.allocation_mode == "flexible"
    assert flexible.objective.per_stall_target_inr is None
    assert [slot.min_inr for slot in flexible.slots] == [20000, 12000, 12000]

    with pytest.raises(ObjectiveError):
        SponsorshipObjective(
            event_id="fest",
            target_inr=50000,
            required_stalls=3,
            allocation_mode="equal",
        )

    equal = make_plan(
        sponsorship_target_inr=45000,
        sponsorship_min_inr=15000,
        sponsorship_allocation_mode="equal",
        sponsorship_per_stall_inr=15000,
        sponsorship_slot_minimums={},
    )
    assert [slot.min_inr for slot in equal.slots] == [15000, 15000, 15000]

    with pytest.raises(ObjectiveError):
        make_plan(
            sponsorship_target_inr=50000,
            sponsorship_allocation_mode="equal",
            sponsorship_per_stall_inr=15000,
        )


def test_replanning_keeps_confirmed_allocations_locked():
    plan = make_plan()
    plan.add_offer("o20", "cafe_north", 20000)
    plan.add_offer("o30", "brand_c", 30000)
    plan.add_offer("o25", "cafe_bloom", 25000)
    plan.propose()
    confirmed_offer(plan, "o30", "slot_1")

    plan.add_offer("o40", "late_sponsor", 40000)
    plan.propose()

    locked = next(allocation for allocation in plan.allocations if allocation.offer_id == "o30")
    assert locked.status == "confirmed"
    assert locked.slot_id == "slot_1"
    assert next(slot for slot in plan.slots if slot.slot_id == "slot_1").status == "filled"
    # The new offer takes the next free slot; the confirmed slot never moves.
    assert any(
        allocation.offer_id == "o40" and allocation.slot_id == "slot_2"
        for allocation in plan.allocations
        if allocation.status == "proposed"
    )


def test_a_v1_spec_defaults_to_one_stall():
    plan = plan_from_event(
        {
            "name": "Old brief",
            "sponsorship_target_inr": 15000,
            "sponsorship_min_inr": 7500,
        }
    )
    assert plan.objective.required_stalls == 1
    assert len(plan.slots) == 1
