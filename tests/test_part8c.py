"""Part 8, feature 3: Send fan-out, the results reducer, and a single join."""
import json
import operator
from concurrent.futures import ThreadPoolExecutor

from src import llm
from src.classifier import classify_reply
from src.event_graph import EventState, build_event_graph, new_event
from src.graph import build_graph


def labels(*names):
    return [json.dumps({"label": name, "reason": "test"}) for name in names]


def vendor_graph(make_client, prices: dict[str, int]):
    client = make_client(*labels(*(["quote_received"] * len(prices))))
    return build_graph(
        client=client,
        vendor=lambda vendor_id, kind, round_no: f"Rs {prices[vendor_id]} per head.",
    )


def test_three_vendors_fan_out_and_join_once_in_vendor_id_order(make_client):
    prices = {"v1": 250, "v2": 260, "v3": 270}
    graph = build_event_graph(vendor_graph(make_client, prices), "e", "catering")

    # Reverse order on purpose: completion order must not decide the report order.
    state = graph.invoke(new_event("e", "catering", ["v3", "v1", "v2"]))

    assert len(state["results"]) == 3
    assert {result["vendor_id"] for result in state["results"]} == set(prices)
    assert {result["status"] for result in state["results"]} == {"quoted"}
    assert state["log"] == ["joined 3 vendors: v1, v2, v3"]


def test_every_branch_writes_its_own_result(make_client):
    """Without the reducer the branches overwrite each other and only one survives."""
    prices = {"v1": 250, "v2": 260, "v3": 270}
    graph = build_event_graph(vendor_graph(make_client, prices), "e", "catering")

    state = graph.invoke(new_event("e", "catering", ["v1", "v2", "v3"]))

    assert len(state["results"]) == 3
    assert sorted(result["quote"]["price_per_head"] for result in state["results"]) == [
        250, 260, 270,
    ]


def test_the_results_field_really_has_a_reducer():
    metadata = getattr(EventState.__annotations__["results"], "__metadata__", ())
    assert operator.add in metadata


def test_one_vendor_still_joins(make_client):
    graph = build_event_graph(vendor_graph(make_client, {"v1": 250}), "e", "catering")
    state = graph.invoke(new_event("e", "catering", ["v1"]))
    assert len(state["results"]) == 1
    assert state["log"] == ["joined 1 vendors: v1"]


def test_parallel_branches_do_not_corrupt_the_shared_cache(make_client):
    """Fan-out runs classifier calls in threads; the cache is one shared JSON file."""
    client = make_client(json.dumps({"label": "quote_received", "reason": "test"}))
    texts = [f"Rs {200 + number} per head." for number in range(12)]

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda text: classify_reply(text, client=client), texts))

    assert [result.label for result in results] == ["quote_received"] * len(texts)
    cache = json.loads(llm.CACHE_PATH.read_text(encoding="utf-8"))
    assert len(cache) == len(texts)  # no write was lost to a concurrent branch

