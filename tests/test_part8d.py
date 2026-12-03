"""Part 8, feature 4: waiting threads, a simulated clock, and timed chases."""
import json

import pytest

from src.clock import Clock
from src.event_spec import load_event
from src.graph import build_graph
from src.mailbox import Mailbox
from src.persistence import open_checkpointer
from src.runner import (
    deliver,
    pending_payload,
    run_or_resume,
    start_waiting,
    thread_config,
    tick,
    waiting_payload,
)
from src.state import new_thread

EVENT = load_event("spec/event.json")
EVENT_NAME = "e"


def labels(*names):
    return [json.dumps({"label": name, "reason": "test"}) for name in names]


def open_waiting(tmp_path, client, vendor, delay=2, event=None):
    db = str(tmp_path / "t.db")
    saver = open_checkpointer(db)
    box = Mailbox(db)
    clock = Clock(db)
    graph = build_graph(
        client=client,
        vendor=vendor,
        checkpointer=saver,
        event=event,
        track="catering",
        mailbox=box,
        clock=clock,
        event_name=EVENT_NAME,
        delay_for=lambda vendor_id: delay,
    )
    return graph, saver, box, clock, db


def close(saver, box, clock):
    saver.conn.close()
    box.close()
    clock.close()


def test_a_thread_with_no_due_mail_parks_without_classifying(tmp_path, make_client):
    client = make_client(*labels("quote_received"))
    graph, saver, box, clock, _ = open_waiting(tmp_path, client, lambda v, k, r: "Rs 260 per head")
    config = thread_config(EVENT_NAME, "cat_01")

    how, state = run_or_resume(graph, config, new_thread("cat_01"))

    assert how == "started"
    assert state["status"] == "waiting"
    assert client.calls == []                      # nothing to classify yet
    assert waiting_payload(graph, config)["kind"] == "waiting"
    assert pending_payload(graph, config) is None  # not an operator decision
    key = f"{EVENT_NAME}:cat_01"
    assert box.count_due(key, now=0) == 0          # scheduled for day 2
    assert box.count_due(key, now=2) == 1
    close(saver, box, clock)


def test_tick_delivers_the_reply_and_resumes_the_thread(tmp_path, make_client):
    client = make_client(*labels("quote_received"))
    graph, saver, box, clock, _ = open_waiting(tmp_path, client, lambda v, k, r: "Rs 260 per head")
    config = thread_config(EVENT_NAME, "cat_01")
    run_or_resume(graph, config, new_thread("cat_01"))

    now, resumed = tick(graph, EVENT_NAME, ["cat_01"], box, clock, days=2)

    assert now == 2
    assert "cat_01" in resumed
    state = resumed["cat_01"]
    assert state["status"] == "quoted"
    assert state["label"] == "quote_received"
    assert state["last_message_id"] == 1
    assert len(client.calls) == 1
    close(saver, box, clock)


def test_a_restart_between_send_and_tick_loses_nothing_and_sends_nothing_twice(
    tmp_path, make_client
):
    client = make_client(*labels("quote_received"))
    graph, saver, box, clock, db = open_waiting(tmp_path, client, lambda v, k, r: "Rs 260 per head")
    config = thread_config(EVENT_NAME, "cat_01")
    run_or_resume(graph, config, new_thread("cat_01"))
    key = f"{EVENT_NAME}:cat_01"

    # Replaying the send must return the original id, not post a second message.
    assert box.send(key, "duplicate", deliver_at=0, ref=f"{key}:outreach:1") == 1
    assert box.count_due(key, now=10) == 1

    close(saver, box, clock)  # the process is gone

    saver = open_checkpointer(db)
    box = Mailbox(db)
    clock = Clock(db)
    graph = build_graph(
        client=client, vendor=lambda v, k, r: "Rs 260 per head", checkpointer=saver,
        mailbox=box, clock=clock, event_name=EVENT_NAME, delay_for=lambda vendor_id: 2,
    )

    how, _ = run_or_resume(graph, config, new_thread("cat_01"))
    assert how == "waiting"  # the parked checkpoint is reused, not restarted

    now, resumed = tick(graph, EVENT_NAME, ["cat_01"], box, clock, days=2)
    assert now == 2
    assert resumed["cat_01"]["status"] == "quoted"
    assert box.count_due(key, now=10) == 1  # still one message, not two
    close(saver, box, clock)


def test_delivering_to_a_thread_that_is_not_waiting_is_refused(tmp_path, make_client):
    graph, saver, box, clock, _ = open_waiting(
        tmp_path, make_client(*labels("quote_received")), lambda v, k, r: "Rs 260 per head"
    )
    config = thread_config(EVENT_NAME, "cat_01")
    with pytest.raises(ValueError, match="not waiting"):
        deliver(graph, config, {"id": 1, "body": "Rs 260 per head"})
    close(saver, box, clock)


def test_a_silent_vendor_is_chased_on_a_later_day(tmp_path, make_client):
    replies = iter(["", "Rs 260 per head"])
    client = make_client(*labels("quote_received"))
    graph, saver, box, clock, _ = open_waiting(
        tmp_path, client, lambda v, k, r: next(replies)
    )
    config = thread_config(EVENT_NAME, "cat_01")
    key = f"{EVENT_NAME}:cat_01"
    run_or_resume(graph, config, new_thread("cat_01"))

    _, first = tick(graph, EVENT_NAME, ["cat_01"], box, clock, days=2)

    # The empty reply was classified without a model call; a chase is now scheduled.
    assert first["cat_01"]["status"] == "waiting"
    assert first["cat_01"]["label"] == "no_response"
    assert first["cat_01"]["chase_count"] == 1
    assert client.calls == []
    cursor = first["cat_01"]["last_message_id"]
    assert box.count_due(key, after_id=cursor, now=2) == 0
    assert box.count_due(key, after_id=cursor, now=4) == 1

    _, second = tick(graph, EVENT_NAME, ["cat_01"], box, clock, days=2)

    assert second["cat_01"]["status"] == "quoted"
    assert second["cat_01"]["chase_count"] == 1
    assert len(client.calls) == 1
    close(saver, box, clock)


def test_a_rule_break_still_waits_for_the_operator_not_the_mailbox(tmp_path, make_client):
    client = make_client(*labels("quote_received"))
    graph, saver, box, clock, _ = open_waiting(
        tmp_path, client, lambda v, k, r: "Rs 290 per head", delay=2, event=EVENT
    )
    config = thread_config(EVENT_NAME, "cat_03")
    run_or_resume(graph, config, new_thread("cat_03"))

    _, resumed = tick(graph, EVENT_NAME, ["cat_03"], box, clock, days=2)

    assert resumed["cat_03"]["status"] == "needs_approval"
    assert waiting_payload(graph, config) is None
    payload = pending_payload(graph, config)
    assert payload["kind"] == "rule_break"
    assert payload["flags"] == ["over_budget"]

    # Another tick must not touch a thread that is waiting for a person.
    _, again = tick(graph, EVENT_NAME, ["cat_03"], box, clock, days=1)
    assert again == {}
    close(saver, box, clock)


def test_start_waiting_parks_every_thread(tmp_path, make_client):
    client = make_client(*labels("quote_received"))
    graph, saver, box, clock, _ = open_waiting(tmp_path, client, lambda v, k, r: "Rs 260 per head")
    results = start_waiting(graph, EVENT_NAME, ["cat_01", "cat_02"])

    assert {how for how, _ in results.values()} == {"started"}
    assert {state["status"] for _, state in results.values()} == {"waiting"}
    assert client.calls == []
    assert box.waiting(now=0) == []
    assert box.waiting(now=2) == [f"{EVENT_NAME}:cat_01", f"{EVENT_NAME}:cat_02"]
    close(saver, box, clock)
