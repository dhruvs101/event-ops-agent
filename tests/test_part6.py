import csv
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from src.confirm import confirm_vendor
from src.event_spec import load_event
from src.ledger import SIGNS, Ledger, LedgerError
from src.purchase_orders import build_po, render_po, slug, write_po

EVENT = load_event("spec/event.json")  # 80 people, 40,000 total, catering budget 22,000
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def quote(vendor_id, price, advance=None, status="quoted"):
    return {"vendor_id": vendor_id, "price_per_head": price, "advance_pct": advance, "status": status}


@pytest.fixture
def ledger(tmp_path):
    ledger = Ledger(str(tmp_path / "t.db"))
    yield ledger
    ledger.close()


# ---- the ledger ----

def test_an_empty_ledger_has_no_money(ledger):
    assert ledger.balance() == 0


def test_the_event_budget_is_recorded_once(ledger):
    assert ledger.ensure_funds(EVENT) is True
    assert ledger.ensure_funds(EVENT) is False  # a restart must not add it twice
    assert ledger.balance() == 40000


def test_a_commitment_reduces_the_balance_and_the_track_room(ledger):
    ledger.ensure_funds(EVENT)
    ledger.commit(EVENT, "catering", "cat_02", 19200)
    assert ledger.balance() == 20800
    assert ledger.committed("catering") == 19200
    assert ledger.remaining_in_track(EVENT, "catering") == 2800


def test_tentative_money_never_funds_spending(ledger):
    ledger.ensure_funds(EVENT)
    ledger.add("sponsorship_tentative", 15000, ref="promise:cafe_1")
    assert ledger.balance() == 40000
    assert ledger.tentative() == 15000


def test_confirmed_sponsorship_adds_to_the_balance(ledger):
    ledger.ensure_funds(EVENT)
    ledger.add("sponsorship_confirmed", 5000, ref="paid:cafe_1")
    assert ledger.balance() == 45000


def test_going_over_the_track_budget_is_refused(ledger):
    ledger.ensure_funds(EVENT)
    with pytest.raises(LedgerError, match="over the catering budget"):
        ledger.commit(EVENT, "catering", "cat_03", 23200)


def test_an_exception_may_exceed_the_track_budget(ledger):
    ledger.ensure_funds(EVENT)
    assert ledger.commit(EVENT, "catering", "cat_03", 23200, over_track_ok=True) is True
    assert ledger.balance() == 16800


def test_no_exception_can_spend_money_that_is_not_there(ledger):
    ledger.ensure_funds(EVENT)
    with pytest.raises(LedgerError, match="not enough confirmed money"):
        ledger.commit(EVENT, "catering", "cat_03", 40001, over_track_ok=True)


def test_committing_the_same_thing_again_changes_nothing(ledger):
    ledger.ensure_funds(EVENT)
    assert ledger.commit(EVENT, "catering", "cat_02", 19200) is True
    assert ledger.commit(EVENT, "catering", "cat_02", 19200) is False
    assert ledger.balance() == 20800


def test_committing_a_different_amount_for_the_same_vendor_is_refused(ledger):
    ledger.ensure_funds(EVENT)
    ledger.commit(EVENT, "catering", "cat_02", 19200)
    with pytest.raises(LedgerError, match="different details"):
        ledger.commit(EVENT, "catering", "cat_02", 100)


@pytest.mark.parametrize("bad", [-1, 1.5, "100", True])
def test_amounts_must_be_whole_rupees_zero_or_more(ledger, bad):
    with pytest.raises(LedgerError):
        ledger.add("funds", bad, ref="x")


def test_an_unknown_kind_is_refused(ledger):
    with pytest.raises(LedgerError):
        ledger.add("gift", 10, ref="x")


def test_the_ledger_survives_a_restart(tmp_path):
    first = Ledger(str(tmp_path / "t.db"))
    first.ensure_funds(EVENT)
    first.commit(EVENT, "catering", "cat_02", 19200)
    first.close()
    second = Ledger(str(tmp_path / "t.db"))
    assert second.balance() == 20800
    assert len(second.entries()) == 2
    second.close()


@pytest.mark.parametrize("seed", range(5))
def test_the_balance_always_equals_the_sum_of_confirmed_amounts(tmp_path, seed):
    """The PRD's acceptance test: random entries, balance checked against a separate sum."""
    rng = random.Random(seed)
    ledger = Ledger(str(tmp_path / f"r{seed}.db"))
    expected = 0
    for number in range(200):
        kind = rng.choice(list(SIGNS))
        amount = rng.randrange(0, 5000)
        ledger.add(kind, amount, ref=f"r{number}")
        if kind in ("funds", "sponsorship_confirmed"):
            expected += amount
        elif kind == "commitment":
            expected -= amount
        assert ledger.balance() == expected
    ledger.close()


def test_the_export_has_a_running_balance_that_ends_at_the_balance(tmp_path, ledger):
    ledger.ensure_funds(EVENT)
    ledger.add("sponsorship_tentative", 15000, ref="promise:cafe_1")
    ledger.commit(EVENT, "catering", "cat_02", 19200)
    final = ledger.export_csv(str(tmp_path / "out" / "ledger.csv"))
    rows = list(csv.DictReader(open(tmp_path / "out" / "ledger.csv", encoding="utf-8")))
    assert final == ledger.balance() == 20800
    assert [r["balance_after"] for r in rows] == ["40000", "40000", "20800"]


# ---- purchase orders ----

def test_the_order_arithmetic_without_an_advance():
    po = build_po(EVENT, "catering", quote("cat_02", 240))
    assert (po["total"], po["advance_amount"], po["balance_due"]) == (19200, 0, 19200)


def test_the_order_arithmetic_with_an_advance():
    po = build_po(EVENT, "catering", quote("cat_04", 250, 60, "approved_exception"))
    assert (po["total"], po["advance_amount"], po["balance_due"]) == (20000, 12000, 8000)
    assert po["approval"] == "operator exception"


def test_rounding_never_loses_a_rupee():
    event = {**EVENT, "people": 7}
    po = build_po(event, "catering", quote("v", 333, 30))
    assert po["total"] == 2331
    assert po["advance_amount"] + po["balance_due"] == po["total"]


def test_the_order_number_is_stable_and_clean():
    assert slug("GDG Campus Meetup") == "GDG-CAMPUS-MEETUP"
    po = build_po(EVENT, "catering", quote("cat_02", 240))
    assert po["po_number"] == "PO-GDG-CAMPUS-MEETUP-CATERING-CAT-02"


def test_the_order_text_says_it_is_simulated():
    text = render_po(build_po(EVENT, "catering", quote("cat_02", 240)))
    assert "SIMULATED" in text
    assert "Total: Rs 19200" in text


def test_writing_an_order_twice_gives_the_same_file(tmp_path):
    po = build_po(EVENT, "catering", quote("cat_02", 240))
    first = write_po(po, str(tmp_path)).read_text(encoding="utf-8")
    second = write_po(po, str(tmp_path)).read_text(encoding="utf-8")
    assert first == second


# ---- confirming a vendor ----

def test_confirming_commits_the_money_and_writes_the_order(tmp_path, ledger):
    ledger.ensure_funds(EVENT)
    path, po = confirm_vendor(EVENT, "catering", quote("cat_02", 240), ledger, str(tmp_path))
    assert path.exists()
    assert ledger.committed("catering") == po["total"] == 19200


def test_confirming_twice_does_not_spend_twice(tmp_path, ledger):
    ledger.ensure_funds(EVENT)
    confirm_vendor(EVENT, "catering", quote("cat_02", 240), ledger, str(tmp_path))
    confirm_vendor(EVENT, "catering", quote("cat_02", 240), ledger, str(tmp_path))
    assert ledger.balance() == 20800


def test_a_crash_between_the_commit_and_the_file_is_repaired_by_running_again(tmp_path, ledger):
    ledger.ensure_funds(EVENT)
    ledger.commit(EVENT, "catering", "cat_02", 19200)  # the commit happened, the file did not
    path, _ = confirm_vendor(EVENT, "catering", quote("cat_02", 240), ledger, str(tmp_path))
    assert path.exists()
    assert ledger.balance() == 20800


def test_an_ordinary_quote_over_the_track_budget_is_refused(tmp_path, ledger):
    ledger.ensure_funds(EVENT)
    with pytest.raises(LedgerError):
        confirm_vendor(EVENT, "catering", quote("cat_03", 290), ledger, str(tmp_path))
    assert ledger.committed() == 0


def test_an_operator_exception_over_the_track_budget_goes_through(tmp_path, ledger):
    ledger.ensure_funds(EVENT)
    _, po = confirm_vendor(
        EVENT, "catering", quote("cat_03", 290, status="approved_exception"), ledger, str(tmp_path)
    )
    assert ledger.committed("catering") == po["total"] == 23200


def test_a_track_cannot_confirm_a_second_vendor(tmp_path, ledger):
    ledger.ensure_funds(EVENT)
    confirm_vendor(EVENT, "catering", quote("cat_02", 240), ledger, str(tmp_path))
    with pytest.raises(LedgerError, match="already has a confirmed vendor: cat_02"):
        confirm_vendor(EVENT, "catering", quote("cat_01", 260), ledger, str(tmp_path))


# ---- the console, one process per command ----

def console(cwd, db, *words):
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}
    return subprocess.run(
        [sys.executable, "-m", "scripts.operator_console", *words, "--offline", "--db", str(db)],
        cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8",
    )


def approved_event(tmp_path):
    db = tmp_path / "console.db"
    console(tmp_path, db, "run")
    console(tmp_path, db, "decide", "cat_03", "reject")
    console(tmp_path, db, "decide", "cat_04", "accept")
    console(tmp_path, db, "run")
    console(tmp_path, db, "decide", "catering", "approve")
    return db


def test_the_money_flow_end_to_end(tmp_path):
    db = approved_event(tmp_path)

    before = console(tmp_path, db, "ledger")
    assert "balance Rs 40000" in before.stdout

    confirmed = console(tmp_path, db, "confirm", "cat_02")
    assert confirmed.returncode == 0, confirmed.stderr
    assert "Rs 19200 committed" in confirmed.stdout
    assert "balance Rs 20800" in confirmed.stdout
    assert "TRACK catering: committed Rs 19200 of Rs 22000 (left Rs 2800)" in confirmed.stdout
    orders = list((tmp_path / "output" / "purchase_orders").glob("*.md"))
    assert [o.name for o in orders] == ["PO-GDG-CAMPUS-MEETUP-CATERING-CAT-02.md"]

    again = console(tmp_path, db, "confirm", "cat_02")  # repeating it spends nothing more
    assert again.returncode == 0
    assert "balance Rs 20800" in again.stdout

    exported = console(tmp_path, db, "export")
    assert "final balance Rs 20800" in exported.stdout
    rows = list(csv.DictReader(open(tmp_path / "output" / "ledger.csv", encoding="utf-8")))
    assert rows[-1]["balance_after"] == "20800"


def test_the_console_refuses_a_second_caterer(tmp_path):
    db = approved_event(tmp_path)
    console(tmp_path, db, "confirm", "cat_02")
    second = console(tmp_path, db, "confirm", "cat_01")
    assert second.returncode != 0
    assert "already has a confirmed vendor: cat_02" in second.stderr


def test_the_console_refuses_to_confirm_before_approval(tmp_path):
    db = tmp_path / "console.db"
    console(tmp_path, db, "run")
    early = console(tmp_path, db, "confirm", "cat_01")
    assert early.returncode != 0
    assert "not approved yet" in early.stderr


def test_the_console_refuses_a_vendor_that_is_not_on_the_shortlist(tmp_path):
    db = approved_event(tmp_path)
    not_listed = console(tmp_path, db, "confirm", "cat_05")
    assert not_listed.returncode != 0
    assert "not on the approved catering shortlist" in not_listed.stderr
