"""One wrapper around the Groq API: model per role, retry with backoff, reply cache."""
import hashlib
import json
import os
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import APIConnectionError, Groq, InternalServerError, RateLimitError

load_dotenv()  # copies the values in .env into os.environ

MODELS = {
    "persona": os.getenv("PERSONA_MODEL", "openai/gpt-oss-20b"),
    "classifier": os.getenv("CLASSIFIER_MODEL", "openai/gpt-oss-120b"),
    "extractor": os.getenv("EXTRACTOR_MODEL", "openai/gpt-oss-120b"),
    "drafter": os.getenv("DRAFTER_MODEL", "openai/gpt-oss-20b"),
    "negotiator": os.getenv("NEGOTIATOR_MODEL", "openai/gpt-oss-120b"),
    "operator": os.getenv("OPERATOR_MODEL", "openai/gpt-oss-120b"),
}
CACHE_PATH = Path("logs/llm_cache.json")
MAX_RETRIES = 4
RETRYABLE = (RateLimitError, APIConnectionError, InternalServerError)

_client = None
# The cache is one JSON file. Parallel vendor branches share it, so reads and writes
# are serialised in this process; os.replace makes each write atomic for other processes.
_cache_lock = threading.Lock()

# Counters for the evaluation harness. They count model calls, not messages: a cache hit
# is a call the workflow avoided, which is exactly what the cost budget measures.
_stats_lock = threading.Lock()
_stats = {"calls": 0, "hits": 0}


def reset_stats() -> None:
    with _stats_lock:
        _stats["calls"] = 0
        _stats["hits"] = 0


def get_stats() -> dict:
    with _stats_lock:
        return dict(_stats)


def get_client() -> Groq:
    """Build the Groq client on first use, so importing this file needs no key."""
    global _client
    if _client is None:
        _client = Groq()  # reads GROQ_API_KEY from the environment
    return _client


def _cache_key(request: dict, seed) -> str:
    raw = json.dumps([request, seed], sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _read_cache() -> dict:
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    return {}


def _write_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = CACHE_PATH.with_suffix(CACHE_PATH.suffix + ".tmp")
    temp.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    os.replace(temp, CACHE_PATH)  # atomic: a reader sees the old file or the new one


def _messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _content(response) -> str:
    return response.choices[0].message.content


def _tool_arguments(response) -> str:
    calls = response.choices[0].message.tool_calls
    if not calls:
        raise ValueError("the model did not call the tool")
    return calls[0].function.arguments


def _complete(request: dict, seed, client, pick) -> str:
    """Send a request with cache and retry. pick(response) pulls the text out of the reply."""
    key = _cache_key(request, seed)
    with _cache_lock:
        cache = _read_cache()
        if key in cache:
            with _stats_lock:
                _stats["hits"] += 1
            return cache[key]

    client = client or get_client()
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(**request)
            break
        except RETRYABLE:
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(2 ** attempt)  # wait 1s, 2s, 4s between tries

    with _stats_lock:
        _stats["calls"] += 1
    text = pick(response)
    with _cache_lock:
        cache = _read_cache()  # re-read: another branch may have written while we waited
        cache[key] = text
        _write_cache(cache)
    return text


def chat(role, system, user, *, json_mode=False, schema=None, temperature=0.0, seed=0, client=None) -> str:
    """Send one prompt and return the reply text. Same inputs plus same seed = cached reply.

    seed only namespaces the cache; it is not sent to the model. Pass a different
    seed to force a fresh call, as the classifier does on a retry.
    schema is a JSON Schema dict; it asks Groq for structured output.
    """
    request = {
        "model": MODELS[role],
        "messages": _messages(system, user),
        "temperature": temperature,
    }
    if schema is not None:
        request["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": schema},
        }
    elif json_mode:
        request["response_format"] = {"type": "json_object"}
    return _complete(request, seed, client, _content)


def call_tool(role, system, user, tool, *, temperature=0.0, seed=0, client=None) -> str:
    """Force the model to call one tool and return the arguments it chose, as a JSON string."""
    request = {
        "model": MODELS[role],
        "messages": _messages(system, user),
        "temperature": temperature,
        "tools": [tool],
        "tool_choice": {"type": "function", "function": {"name": tool["function"]["name"]}},
    }
    return _complete(request, seed, client, _tool_arguments)


def chat_tools(role, messages, tools, *, temperature=0.0, client=None):
    """One turn of a tool-calling loop. Returns the raw message (content + tool_calls).

    This is deliberately not cached. The messages contain the results of earlier tool
    calls, so the request is different on every step; caching would hide the loop. The
    negotiator is bounded to a handful of calls per thread, so the quota cost is small.
    """
    request = {
        "model": MODELS[role],
        "messages": messages,
        "temperature": temperature,
        "tools": tools,
        "tool_choice": "auto",
    }
    client = client or get_client()
    with _stats_lock:
        _stats["calls"] += 1
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(**request)
            return response.choices[0].message
        except RETRYABLE:
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(2 ** attempt)
