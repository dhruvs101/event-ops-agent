from types import SimpleNamespace

import pytest

from src import llm


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    """Every test gets its own empty cache file, so tests never touch logs/."""
    monkeypatch.setattr(llm, "CACHE_PATH", tmp_path / "llm_cache.json")


@pytest.fixture
def make_client():
    """Build a fake Groq client that returns (or raises) the given replies in order."""

    def build(*replies):
        calls = []

        def create(**request):
            calls.append(request)
            reply = replies[min(len(calls) - 1, len(replies) - 1)]
            if isinstance(reply, Exception):
                raise reply
            message = SimpleNamespace(content=reply)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        client.calls = calls
        return client

    return build
