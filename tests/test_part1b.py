import httpx
import pytest
from groq import InternalServerError, RateLimitError

from src import llm
from src.classifier import classify_reply

GOOD = '{"label": "quote_received", "reason": "gives a price"}'


def make_rate_limit_error():
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com"))
    return RateLimitError("slow down", response=response, body=None)


def make_server_error():
    response = httpx.Response(500, request=httpx.Request("POST", "https://api.groq.com"))
    return InternalServerError("server exploded", response=response, body=None)


# ---- llm.py ----

def test_chat_returns_text_and_second_call_uses_cache(make_client):
    client = make_client("hello")
    first = llm.chat("persona", "sys", "hi", client=client)
    second = llm.chat("persona", "sys", "hi", client=client)
    assert first == second == "hello"
    assert len(client.calls) == 1


def test_different_seed_skips_the_cache(make_client):
    client = make_client("a", "b")
    assert llm.chat("persona", "sys", "hi", seed=0, client=client) == "a"
    assert llm.chat("persona", "sys", "hi", seed=1, client=client) == "b"
    assert len(client.calls) == 2


def test_rate_limit_is_retried(make_client, monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    client = make_client(make_rate_limit_error(), make_rate_limit_error(), "finally")
    assert llm.chat("persona", "sys", "hi", client=client) == "finally"
    assert len(client.calls) == 3


def test_server_error_is_retried(make_client, monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    client = make_client(make_server_error(), "finally")
    assert llm.chat("persona", "sys", "hi", client=client) == "finally"
    assert len(client.calls) == 2


def test_rate_limit_gives_up_after_max_retries(make_client, monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    client = make_client(make_rate_limit_error())
    with pytest.raises(RateLimitError):
        llm.chat("persona", "sys", "hi", client=client)
    assert len(client.calls) == llm.MAX_RETRIES


def test_json_mode_sets_response_format(make_client):
    client = make_client("{}")
    llm.chat("classifier", "sys", "hi", json_mode=True, client=client)
    assert client.calls[0]["response_format"] == {"type": "json_object"}


def test_schema_sets_json_schema_format(make_client):
    client = make_client("{}")
    schema = {"type": "object", "properties": {"x": {"type": "string"}}}
    llm.chat("classifier", "sys", "hi", schema=schema, client=client)
    assert client.calls[0]["response_format"]["json_schema"]["schema"] == schema


# ---- classifier.py ----

def test_blank_reply_is_no_response_without_calling_the_llm(make_client):
    client = make_client("never used")
    result = classify_reply("   ", client=client)
    assert result.label == "no_response"
    assert len(client.calls) == 0


def test_valid_json_is_parsed(make_client):
    result = classify_reply("Rs 260 per head", client=make_client(GOOD))
    assert result.label == "quote_received"


def test_the_classification_schema_is_sent_to_the_model(make_client):
    client = make_client(GOOD)
    classify_reply("Rs 260 per head", client=client)
    schema = client.calls[0]["response_format"]["json_schema"]["schema"]
    assert "label" in schema["properties"]


def test_bad_json_is_retried(make_client):
    client = make_client("not json at all", GOOD)
    result = classify_reply("Rs 260 per head", client=client)
    assert result.label == "quote_received"
    assert len(client.calls) == 2
    # The retry must carry the validation error, not just repeat the question.
    assert "invalid" in client.calls[1]["messages"][1]["content"]


def test_unknown_label_is_retried(make_client):
    client = make_client('{"label": "maybe", "reason": "x"}', GOOD)
    assert classify_reply("hello", client=client).label == "quote_received"
    assert len(client.calls) == 2


def test_declined_is_parsed(make_client):
    client = make_client('{"label": "declined", "reason": "fully booked"}')
    result = classify_reply("Sorry, we are booked that day", client=client)
    assert result.label == "declined"


def test_detail_missing_is_parsed(make_client):
    client = make_client('{"label": "detail_missing", "reason": "asks for headcount"}')
    result = classify_reply("How many guests are you expecting?", client=client)
    assert result.label == "detail_missing"


def test_price_moved_without_earlier_quote_is_treated_as_first_quote(make_client):
    client = make_client('{"label": "price_moved", "reason": "it is Rs 300 now"}')
    result = classify_reply("it is Rs 300 now", client=client)
    assert result.label == "quote_received"
    assert len(client.calls) == 1


def test_price_moved_is_allowed_with_an_earlier_quote(make_client):
    moved = '{"label": "price_moved", "reason": "up from 260"}'
    result = classify_reply("now Rs 300", last_quote=260, client=make_client(moved))
    assert result.label == "price_moved"


def test_gives_up_after_two_bad_answers(make_client):
    client = make_client("garbage")
    with pytest.raises(ValueError):
        classify_reply("hello", client=client)
    assert len(client.calls) == 2


def test_earlier_quote_is_shown_to_the_model(make_client):
    client = make_client(GOOD)
    classify_reply("now Rs 300", last_quote=260, client=client)
    assert "260" in client.calls[0]["messages"][1]["content"]
