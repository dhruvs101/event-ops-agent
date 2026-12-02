import json

import pytest

from src.graph import MAX_CHASES, MAX_FOLLOWUPS, build_graph
from src.mock_vendor import get_reply
from src.state import new_thread


def labels(*names):
    return [json.dumps({"label": n, "reason": "test"}) for n in names]


# ---- the canned vendors ----

def test_friendly_vendor_quotes_immediately():
    assert "Rs 260" in get_reply("cat_01", "outreach", 1)


def test_slow_vendor_is_silent_for_two_contacts_then_quotes():
    assert get_reply("cat_02", "outreach", 1) == ""
    assert get_reply("cat_02", "chase", 2) == ""
    assert "Rs 240" in get_reply("cat_02", "chase", 3)


def test_vague_vendor_only_quotes_after_a_followup():
    assert get_reply("cat_03", "chase", 2) != ""
    assert "Rs" not in get_reply("cat_03", "chase", 2)
    assert "Rs 290" in get_reply("cat_03", "followup", 3)


def test_pushy_vendor_demands_advance():
    assert "60% advance" in get_reply("cat_04", "outreach", 1)


def test_flaky_vendor_replies_once_then_ghosts():
    assert get_reply("cat_05", "outreach", 1) != ""
    assert get_reply("cat_05", "followup", 2) == ""
    assert get_reply("cat_05", "chase", 3) == ""


# ---- whole threads through the graph (classifier labels are scripted) ----

def run(make_client, vendor_id, *label_names):
    client = make_client(*labels(*label_names))
    result = build_graph(client=client).invoke(new_thread(vendor_id))
    return result, client


def test_friendly_thread_closes_with_no_chasing(make_client):
    result, _ = run(make_client, "cat_01", "quote_received")
    assert result["status"] == "quoted"
    assert (result["followup_count"], result["chase_count"]) == (0, 0)


def test_slow_thread_is_chased_twice_then_quotes(make_client):
    result, client = run(make_client, "cat_02", "quote_received")
    assert result["status"] == "quoted"
    assert result["chase_count"] == 2
    assert len(client.calls) == 1  # the silent replies cost no LLM calls


def test_vague_thread_is_chased_then_followed_up_then_quotes(make_client):
    result, _ = run(make_client, "cat_03", "detail_missing", "quote_received")
    assert result["status"] == "quoted"
    assert (result["chase_count"], result["followup_count"]) == (1, 1)


def test_flaky_thread_is_dropped_after_the_limits(make_client):
    result, _ = run(make_client, "cat_05", "detail_missing")
    assert result["status"] == "dropped"
    assert result["followup_count"] == 1
    assert result["chase_count"] == MAX_CHASES
    assert "gave up" in result["log"][-1]


def test_followups_are_capped(make_client):
    client = make_client(*labels("detail_missing"))  # the fake repeats its last answer
    # The reply differs each round, so each one is a new prompt and misses the cache.
    graph = build_graph(client=client, vendor=lambda v, k, r: f"we will see {r}")
    result = graph.invoke(new_thread("cat_03"))
    assert result["status"] == "dropped"
    assert result["followup_count"] == MAX_FOLLOWUPS
    assert result["chase_count"] == 0
    assert len(client.calls) == MAX_FOLLOWUPS + 1


def test_chases_are_capped(make_client):
    graph = build_graph(client=make_client("unused"), vendor=lambda v, k, r: "")
    result = graph.invoke(new_thread("cat_02"))
    assert result["status"] == "dropped"
    assert result["chase_count"] == MAX_CHASES


def test_diagram_shows_the_loops(make_client):
    diagram = build_graph(client=make_client("{}")).get_graph().draw_mermaid()
    assert "chase --> classify" in diagram
    assert "ask_followup --> classify" in diagram
