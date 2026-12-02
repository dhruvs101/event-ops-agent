import json
from typing import get_args

import pytest

from src.classifier import Label
from src.graph import BRANCH_STATUS, LABEL_TO_NODE, build_graph
from src.state import new_thread


def reply_with(label):
    return json.dumps({"label": label, "reason": "test"})


@pytest.mark.parametrize("label, expected_node", list(LABEL_TO_NODE.items()))
def test_each_label_routes_to_its_node(make_client, label, expected_node):
    last_quote = 260 if label == "price_moved" else None
    graph = build_graph(client=make_client(reply_with(label)))
    result = graph.invoke(
        new_thread("cat_01", reply_text="Rs 260 per head", last_quote=last_quote)
    )

    assert result["label"] == label
    assert result["action"] == expected_node
    assert result["status"] == BRANCH_STATUS[expected_node]
    assert len(result["log"]) == 2
    assert result["log"][0].startswith(f"cat_01: classified as {label}")
    assert result["log"][1] == f"cat_01: routed to {expected_node}"


def test_blank_reply_routes_to_chase_without_calling_the_llm(make_client):
    client = make_client(reply_with("quote_received"))
    graph = build_graph(client=client)
    result = graph.invoke(new_thread("cat_02"))

    assert result["label"] == "no_response"
    assert result["action"] == "chase"
    assert client.calls == []


def test_price_moved_without_a_previous_quote_becomes_a_first_quote(make_client):
    client = make_client(reply_with("price_moved"))
    graph = build_graph(client=client)
    result = graph.invoke(new_thread("cat_03", reply_text="Rs 300 per head"))

    assert result["label"] == "quote_received"
    assert result["action"] == "handle_quote"


def test_every_log_entry_names_the_vendor(make_client):
    graph = build_graph(client=make_client(reply_with("declined")))
    result = graph.invoke(new_thread("cat_04", reply_text="fully booked that weekend"))

    assert all(entry.startswith("cat_04:") for entry in result["log"])


def test_unusable_classifier_output_stops_the_run(make_client):
    graph = build_graph(client=make_client("not json"))
    with pytest.raises(ValueError):
        graph.invoke(new_thread("cat_05", reply_text="Rs 260 per head"))


def test_the_five_labels_each_have_a_route():
    assert set(LABEL_TO_NODE) == set(get_args(Label))
    assert set(LABEL_TO_NODE.values()) == set(BRANCH_STATUS)


def test_diagram_contains_every_branch():
    diagram = build_graph().get_graph().draw_mermaid()

    for node_name in LABEL_TO_NODE.values():
        assert f"{node_name}(" in diagram
