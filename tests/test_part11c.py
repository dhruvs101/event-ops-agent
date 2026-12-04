"""Part 11c: the intake form, the transcript and the post-approval booking rule."""
import pytest

from src.booking import book_catering, cheapest_quote
from src.dashboard import supervisor_board
from src.event_spec import load_event, track_budget
from src.ledger import Ledger


def test_cheapest_quote_is_none_for_an_empty_shortlist():
    assert cheapest_quote([]) is None


def test_booking_commits_the_cheapest_quote_and_writes_a_po(tmp_path):
    event = load_event("spec/event.json")
    ledger = Ledger(str(tmp_path / "ledger.db"))
    ledger.ensure_funds(event)
    shortlist = [
        {"vendor_id": "cat_02", "price_per_head": 240, "advance_pct": 25, "status": "quoted"},
        {"vendor_id": "cat_01", "price_per_head": 260, "advance_pct": 20, "status": "quoted"},
    ]

    booking = book_catering(event, shortlist, ledger, str(tmp_path / "output"))

    assert booking["vendor_id"] == "cat_02"
    assert booking["po"]["total"] == 240 * event["people"]
    assert booking["po"]["advance_amount"] == booking["po"]["total"] * 25 // 100
    assert ledger.committed("catering") == booking["po"]["total"]
    assert (tmp_path / "output" / "purchase_orders").is_dir()
    ledger.close()


def test_the_ui_builds_a_custom_event_and_keeps_every_quote_inside_the_cap():
    app = pytest.importorskip("ui.app")
    event = load_event("spec/event.json")
    event.update(
        {
            "people": 120,
            "budget_inr": 60000,
            "sponsorship_target_inr": 18000,
            "sponsorship_min_inr": 9000,
            "budget_shares": {"catering": 0.55, "decor_goodies": 0.30, "reserve": 0.15},
        }
    )
    demo = app.build_demo(event)
    try:
        app.run_event(demo)
        board = supervisor_board(demo["graph"], demo["config"])

        assert board["pending"]["kind"] == "event_plan"
        assert demo["event"]["people"] == 120
        assert len(demo["cafes"]) == 2
        assert demo["transcript"].events
        cap = track_budget(event, "catering")
        for result in board["results"]:
            if result.get("track") == "catering" and result.get("quote"):
                assert result["quote"]["price_per_head"] * event["people"] <= cap
    finally:
        app.close_demo(demo)


def test_approval_books_the_cheapest_caterer_and_confirms_the_held_sponsor():
    app = pytest.importorskip("ui.app")
    demo = app.build_demo()
    try:
        app.run_event(demo)
        board = supervisor_board(demo["graph"], demo["config"])
        cheapest = board["shortlists"]["catering"][0]
        held = [
            sponsor
            for sponsor in board["shortlists"]["sponsorship"]
            if sponsor["status"] == "needs_approval"
        ]
        assert held

        app.decide_plan(demo, "approve")
        after = supervisor_board(demo["graph"], demo["config"])

        assert after["status"] == "approved"
        assert demo["booking"]["vendor_id"] == cheapest["vendor_id"]
        assert demo["booking"]["po"]["total"] == (
            cheapest["price_per_head"] * demo["event"]["people"]
        )
        assert all(
            sponsor["status"] == "confirmed"
            for sponsor in after["shortlists"]["sponsorship"]
        )
        assert demo["ledger"].committed("catering") == demo["booking"]["po"]["total"]
    finally:
        app.close_demo(demo)


def test_intake_validation_names_the_problem():
    app = pytest.importorskip("ui.app")
    spec = load_event("spec/event.json")

    _, errors = app.make_event(
        spec,
        name="",
        event_date=app.dt.date(2026, 12, 20),
        people=80,
        budget=40000,
        target=7500,
        floor=15000,
        area="north",
        share_pct=55,
    )

    assert any("name" in error.lower() for error in errors)
    assert any("minimum offer" in error.lower() for error in errors)
