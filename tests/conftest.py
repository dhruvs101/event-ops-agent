from types import SimpleNamespace

import pytest

from src import llm
from src.offline_client import tool_arguments_from_prompt


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    """Every test gets its own empty cache file, so tests never touch logs/."""
    monkeypatch.setattr(llm, "CACHE_PATH", tmp_path / "llm_cache.json")


@pytest.fixture
def make_client():
    """Build a fake Groq client.

    Plain requests (classification) get `replies` in order, repeating the last one.
    Tool requests (quote extraction) get `tool_replies` in order; without them, the quote
    is read from the vendor reply with regexes. None means "the model skipped the tool".
    Exceptions are raised instead of returned.
    """

    def build(*replies, tool_replies=None):
        calls = []       # plain requests
        tool_calls = []  # tool requests

        def create(**request):
            if "tools" in request:
                tool_calls.append(request)
                if tool_replies is None:
                    reply = tool_arguments_from_prompt(request)
                else:
                    reply = tool_replies[min(len(tool_calls) - 1, len(tool_replies) - 1)]
                if isinstance(reply, Exception):
                    raise reply
                if reply is None:
                    message = SimpleNamespace(content=None, tool_calls=None)
                else:
                    call = SimpleNamespace(function=SimpleNamespace(arguments=reply))
                    message = SimpleNamespace(content=None, tool_calls=[call])
            else:
                calls.append(request)
                reply = replies[min(len(calls) - 1, len(replies) - 1)]
                if isinstance(reply, Exception):
                    raise reply
                message = SimpleNamespace(content=reply, tool_calls=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        client.calls = calls
        client.tool_calls = tool_calls
        return client

    return build
