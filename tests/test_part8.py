"""Part 8, feature 1: the simulated clock and the cursor-based mailbox."""
import pytest

from src.clock import Clock
from src.mailbox import Mailbox


def test_clock_starts_at_day_zero(tmp_path):
    clock = Clock(str(tmp_path / "ops.db"))
    assert clock.now() == 0


def test_advancing_time_survives_a_restart(tmp_path):
    path = str(tmp_path / "ops.db")
    Clock(path).advance(3)

    reopened = Clock(path)  # a new process would open the same file
    assert reopened.now() == 3
    assert reopened.advance(2) == 5


def test_time_cannot_move_backwards(tmp_path):
    clock = Clock(str(tmp_path / "ops.db"))
    with pytest.raises(ValueError):
        clock.advance(-1)


def test_a_message_is_not_due_before_its_day(tmp_path):
    box = Mailbox(str(tmp_path / "ops.db"))
    box.send("GDG:cat_01", "Rs 260 per head", deliver_at=2)

    assert box.take("GDG:cat_01", now=0) is None
    assert box.take("GDG:cat_01", now=1) is None
    assert box.take("GDG:cat_01", now=2) == {"id": 1, "body": "Rs 260 per head"}


def test_messages_arrive_in_the_order_they_were_sent(tmp_path):
    box = Mailbox(str(tmp_path / "ops.db"))
    box.send("GDG:cat_02", "first", deliver_at=1)
    box.send("GDG:cat_02", "second", deliver_at=1)

    assert box.take("GDG:cat_02", now=1)["body"] == "first"
    assert box.take("GDG:cat_02", after_id=1, now=1)["body"] == "second"
    assert box.take("GDG:cat_02", after_id=2, now=1) is None


def test_reading_the_same_message_twice_is_safe(tmp_path):
    """A crash before the checkpoint means the node runs again; it must see the reply."""
    box = Mailbox(str(tmp_path / "ops.db"))
    box.send("GDG:cat_03", "Rs 290 per head", deliver_at=0)

    first = box.take("GDG:cat_03", now=0)
    again = box.take("GDG:cat_03", now=0)  # same cursor: the step is being replayed
    assert first == again == {"id": 1, "body": "Rs 290 per head"}


def test_threads_do_not_see_each_others_mail(tmp_path):
    box = Mailbox(str(tmp_path / "ops.db"))
    box.send("GDG:cat_01", "one", deliver_at=0)
    box.send("GDG:cat_02", "two", deliver_at=0)

    assert box.take("GDG:cat_01", now=0)["body"] == "one"
    assert box.take("GDG:cat_02", now=0)["body"] == "two"


def test_count_due_respects_both_the_cursor_and_the_clock(tmp_path):
    box = Mailbox(str(tmp_path / "ops.db"))
    box.send("GDG:cat_04", "later", deliver_at=5)
    box.send("GDG:cat_04", "now", deliver_at=0)

    assert box.count_due("GDG:cat_04", now=0) == 1
    assert box.count_due("GDG:cat_04", now=5) == 2
    assert box.count_due("GDG:cat_04", after_id=1, now=5) == 1


def test_waiting_lists_due_threads_once_in_a_stable_order(tmp_path):
    box = Mailbox(str(tmp_path / "ops.db"))
    box.send("GDG:cat_02", "a", deliver_at=1)
    box.send("GDG:cat_02", "b", deliver_at=1)
    box.send("GDG:cat_01", "c", deliver_at=0)
    box.send("GDG:cat_03", "d", deliver_at=9)

    assert box.waiting(now=0) == ["GDG:cat_01"]
    assert box.waiting(now=1) == ["GDG:cat_01", "GDG:cat_02"]


def test_the_same_ref_posts_the_message_only_once(tmp_path):
    """A replay after a crash must not send the same message twice."""
    box = Mailbox(str(tmp_path / "ops.db"))

    first = box.send("GDG:cat_01", "hello", deliver_at=0, ref="GDG:cat_01:outreach:1")
    second = box.send("GDG:cat_01", "hello again", deliver_at=0, ref="GDG:cat_01:outreach:1")

    assert first == second == 1
    assert box.count_due("GDG:cat_01", now=0) == 1

