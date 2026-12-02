import json

import pytest

from src.graph import build_graph
from src.state import new_thread


def reply_with(label):
    return json.dumps({"label": label, "reason": "test"})


def fixed_vendor(text):
    return lambda vendor_id, kind, round_no: text


@pytest.mark.parametrize(
    "label, expected_node, expected_status",
    [
        ("quote_received", "handle_quote", "quoted"),
        ("price_moved", "renegotiate", "needs_negotiation"),
        ("declined", "drop_thread", "dropped"),
    ],
)
def test_ending_labels_route_to_their_branch(make_client, label, expected_node, expected_status):
    graph = build_graph(
        client=make_client(reply_with(label)), vendor=fixed_vendor("Rs 260 per head for the veg thali.")
    )
    last_quote = 260 if label == "price_moved" else None
    result = graph.invoke(new_thread("cat_01", last_quote))

    assert result["label"] == label
    assert result["action"] == expected_node
    assert result["status"] == expected_status
    assert len(result["log"]) >= 4  # outreach, reply, classification, routing
    assert "classified as " + label in result["log"][2]
    assert "routed to " + expected_node in result["log"][3]


def test_blank_reply_never_calls_the_llm(make_client):
    client = make_client(reply_with("quote_received"))
    # Silent on the first contact, then a quote.
    replies = iter(["", "Rs 250 per head"])
    graph = build_graph(client=client, vendor=lambda v, k, r: next(replies))
    result = graph.invoke(new_thread("cat_02"))
    assert result["status"] == "quoted"
    assert len(client.calls) == 1  # only the non-blank reply was classified


def test_log_names_the_vendor_in_every_entry(make_client):
    graph = build_graph(
        client=make_client(reply_with("declined")), vendor=fixed_vendor("sorry, fully booked")
    )
    result = graph.invoke(new_thread("cat_03"))
    assert all(entry.startswith("cat_03:") for entry in result["log"])


def test_unusable_classifier_output_stops_the_run(make_client):
    graph = build_graph(client=make_client("garbage"), vendor=fixed_vendor("Rs 260 per head"))
    with pytest.raises(ValueError):
        graph.invoke(new_thread("cat_01"))
