"""Part 12: the guided, day-by-day demo behind the public Streamlit page."""
import threading
from pathlib import Path

import pytest

from src.event_spec import load_event, track_budget
from src.guided_demo import GuidedDemo, build_guided_demo

ROOT = Path(__file__).resolve().parents[1]


def close(demo):
    demo.close()


def test_the_demo_starts_on_day_zero_with_only_due_replies_visible():
    demo = build_guided_demo()
    try:
        assert demo.day == 0
        assert demo.stage == "waiting"
        waiting = {row["thread_id"]: row for row in demo.vendor_rows()}
        # Day zero is only outreach: nobody has replied yet.
        assert all(row["waiting"] for row in demo.vendor_rows())
        assert all(row["price_per_head"] is None for row in demo.vendor_rows())
        assert waiting["cat_01"]["due"] == 1
        assert waiting["cat_02"]["due"] == 2
        assert waiting["cat_03"]["due"] == 1
        assert all(row["waiting"] for row in demo.cafe_rows())

        for vendor_id in ("cat_01", "cat_02", "cat_03"):
            visible = demo.transcript.for_thread(vendor_id, up_to_day=demo.day)
            assert [event["role"] for event in visible] == ["agent"]
    finally:
        close(demo)


def test_advancing_one_day_reveals_only_the_replies_that_are_due():
    demo = build_guided_demo()
    try:
        demo.advance(1)
        assert demo.day == 1

        cat_03 = demo.transcript.for_thread("cat_03", up_to_day=demo.day)
        assert [event["role"] for event in cat_03] == ["agent", "vendor", "agent"]
        assert "serving style" in cat_03[1]["body"]
        assert "per-head rate" in cat_03[2]["body"]

        cat_02 = demo.transcript.for_thread("cat_02", up_to_day=demo.day)
        assert [event["role"] for event in cat_02] == ["agent"]
        assert demo.vendor_rows()[1]["waiting"] is True

        cat_01 = demo.transcript.for_thread("cat_01", up_to_day=demo.day)
        assert [event["role"] for event in cat_01] == ["agent", "vendor"]
        assert "Rs" in cat_01[1]["body"]
        assert demo.vendor_rows()[0]["status"] == "quoted"
    finally:
        close(demo)


def test_the_run_reaches_one_decision_and_approval_books_the_cheapest_caterer():
    demo = build_guided_demo()
    try:
        demo.advance_to_decision()
        board = demo.board()

        assert demo.stage == "decision"
        assert board["pending"]["kind"] == "event_plan"
        assert len(board["pending"]["catering"]) == 3
        assert board["pending"]["catering"][0]["vendor_id"] == "cat_02"
        assert board["pending"]["catering"][0]["price_per_head"] == 239
        assert any(
            sponsor["status"] == "needs_approval"
            for sponsor in board["pending"]["sponsorship"]
        )

        demo.decide("approve")
        after = demo.board()

        assert demo.status == "approved"
        assert demo.stage == "done"
        assert demo.booking["vendor_id"] == "cat_02"
        assert demo.booking["po"]["total"] == 239 * demo.event["people"]
        assert demo.ledger.committed("catering") == demo.booking["po"]["total"]
        assert all(
            sponsor["status"] == "confirmed"
            for sponsor in after["shortlists"]["sponsorship"]
        )
        assert any(demo.output_dir.glob("purchase_orders/*.md"))
        assert any(demo.output_dir.glob("agreements/*.md"))
    finally:
        close(demo)


def test_rejecting_the_plan_books_nothing_and_keeps_the_held_offer_unconfirmed():
    demo = build_guided_demo()
    try:
        demo.advance_to_decision()
        demo.decide("reject")

        assert demo.status == "rejected"
        assert demo.booking is None
        assert demo.ledger.committed("catering") == 0
        assert any(
            sponsor["status"] == "needs_approval"
            for sponsor in demo.board()["shortlists"]["sponsorship"]
        )
    finally:
        close(demo)


def test_custom_intake_keeps_every_quote_inside_the_catering_cap():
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
    demo = build_guided_demo(event)
    try:
        demo.advance_to_decision()
        cap = track_budget(event, "catering")
        for quote in demo.board()["shortlists"]["catering"]:
            assert quote["price_per_head"] * event["people"] <= cap
        assert demo.stage == "decision"
    finally:
        close(demo)


def test_a_demo_closes_every_database_connection():
    demo = GuidedDemo(load_event("spec/event.json"))
    demo.start()
    demo.close()
    assert not demo.dir.exists()


def test_a_demo_survives_a_streamlit_style_thread_switch():
    """A rerun can move the same session to a different script thread."""
    demo = build_guided_demo()
    try:
        errors = []

        def advance_in_a_new_thread():
            try:
                demo.advance(1)
            except Exception as error:  # noqa: BLE001 - the point is to record it
                errors.append(error)

        worker = threading.Thread(target=advance_in_a_new_thread)
        worker.start()
        worker.join()

        assert not errors
        assert demo.day == 1
        assert demo.vendor_rows()[0]["status"] == "quoted"
    finally:
        close(demo)


def test_the_streamlit_page_advances_and_approves_without_an_exception():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "ui" / "app.py"), default_timeout=120).run()
    assert not at.exception

    at = at.sidebar.radio[0].set_value("Guided demo").run()
    assert not at.exception
    at = [button for button in at.button if button.label.startswith("Start the simulation")][0]
    at = at.click().run()
    assert not at.exception

    for _ in range(3):
        at = [button for button in at.button if button.label == "Advance one day"][0]
        at = at.click().run()
        assert not at.exception

    approve = [button for button in at.button if button.label == "Approve plan"][0]
    at = approve.click().run()
    assert not at.exception
    assert any("booked" in success.value.lower() for success in at.success)
