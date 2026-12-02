import json

import httpx
import pytest
from groq import BadRequestError

from src import llm
from src.extractor import (
    MAX_ATTEMPTS,
    RECORD_QUOTE_TOOL,
    ExtractionError,
    Quote,
    extract_quote,
    numbers_in,
)
from src.graph import build_graph
from src.persistence import open_checkpointer
from src.runner import run_or_resume, thread_config
from src.state import new_thread

REPLY = "Rs 260 per head for the veg thali. We need 20% advance."


def args(**fields):
    return json.dumps(fields)


# ---- numbers_in ----

def test_numbers_in_reads_commas_and_percentages():
    assert numbers_in("Rs 1,200 per head, 30% advance") == {1200, 30}


# ---- extract_quote ----

def test_valid_tool_call_gives_a_quote(make_client):
    client = make_client(tool_replies=[args(price_per_head=260, advance_pct=20)])
    quote = extract_quote(REPLY, client=client)
    assert (quote.price_per_head, quote.advance_pct) == (260, 20)


def test_a_reply_with_no_advance_gives_none(make_client):
    client = make_client(tool_replies=[args(price_per_head=260)])
    assert extract_quote("Rs 260 per head", client=client).advance_pct is None


def test_a_price_with_a_comma_is_accepted(make_client):
    client = make_client(tool_replies=[args(price_per_head=1200)])
    assert extract_quote("Rs 1,200 per head", client=client).price_per_head == 1200


def test_the_request_forces_the_record_quote_tool(make_client):
    client = make_client(tool_replies=[args(price_per_head=260)])
    extract_quote("Rs 260 per head", client=client)
    request = client.tool_calls[0]
    assert request["tools"] == [RECORD_QUOTE_TOOL]
    assert request["tool_choice"] == {"type": "function", "function": {"name": "record_quote"}}


def test_a_price_not_in_the_reply_is_rejected_then_retried(make_client):
    client = make_client(tool_replies=[args(price_per_head=300), args(price_per_head=260)])
    quote = extract_quote("Rs 260 per head", client=client)
    assert quote.price_per_head == 260
    assert len(client.tool_calls) == 2
    assert "rejected" in client.tool_calls[1]["messages"][1]["content"]


@pytest.mark.parametrize("bad", ["not json", "{}", args(price_per_head=0), args(price_per_head=260, advance_pct=150)])
def test_invalid_arguments_are_retried(make_client, bad):
    client = make_client(tool_replies=[bad, args(price_per_head=260)])
    assert extract_quote("Rs 260 per head", client=client).price_per_head == 260
    assert len(client.tool_calls) == 2


def test_a_model_that_skips_the_tool_is_retried(make_client):
    client = make_client(tool_replies=[None, args(price_per_head=260)])
    assert extract_quote("Rs 260 per head", client=client).price_per_head == 260


def test_a_bad_request_error_is_retried(make_client):
    response = httpx.Response(400, request=httpx.Request("POST", "https://api.groq.com"))
    error = BadRequestError("tool_use_failed", response=response, body=None)
    client = make_client(tool_replies=[error, args(price_per_head=260)])
    assert extract_quote("Rs 260 per head", client=client).price_per_head == 260


def test_it_gives_up_after_max_attempts(make_client):
    client = make_client(tool_replies=["{}"])
    with pytest.raises(ExtractionError):
        extract_quote("Rs 260 per head", client=client)
    assert len(client.tool_calls) == MAX_ATTEMPTS


def test_the_tool_schema_matches_the_model():
    properties = RECORD_QUOTE_TOOL["function"]["parameters"]["properties"]
    assert set(properties) == set(Quote.model_fields)


# ---- llm.call_tool ----

def test_call_tool_uses_the_cache(make_client):
    client = make_client(tool_replies=[args(price_per_head=260)])
    first = llm.call_tool("extractor", "sys", "hi", RECORD_QUOTE_TOOL, client=client)
    second = llm.call_tool("extractor", "sys", "hi", RECORD_QUOTE_TOOL, client=client)
    assert first == second
    assert len(client.tool_calls) == 1


# ---- inside the graph ----

def test_a_quote_is_stored_in_the_thread_state(make_client):
    client = make_client(json.dumps({"label": "quote_received", "reason": "test"}))
    result = build_graph(client=client).invoke(new_thread("cat_04"))
    assert result["status"] == "quoted"
    assert result["quote"] == {"price_per_head": 250, "advance_pct": 60, "notes": ""}
    assert "extracted quote: Rs 250 per head, advance 60%" in result["log"][-1]


def test_a_failed_extraction_sends_the_thread_to_review(make_client):
    client = make_client(
        json.dumps({"label": "quote_received", "reason": "test"}), tool_replies=["{}"]
    )
    result = build_graph(client=client).invoke(new_thread("cat_01"))
    assert result["status"] == "needs_review"
    assert result["quote"] is None
    assert "could not extract a quote" in result["log"][-1]


def test_the_quote_is_saved_with_the_thread(make_client, tmp_path):
    saver = open_checkpointer(str(tmp_path / "t.db"))
    client = make_client(json.dumps({"label": "quote_received", "reason": "test"}))
    graph = build_graph(client=client, checkpointer=saver)
    config = thread_config("e", "cat_01")
    run_or_resume(graph, config, new_thread("cat_01"))
    assert graph.get_state(config).values["quote"]["price_per_head"] == 260
    saver.conn.close()
