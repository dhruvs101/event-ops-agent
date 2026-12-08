"""Part 18: safe execution logs and recovery hints.

The operator already keeps a durable `activity` list and a `tool_calls` list in the
event context. Those are business records. This module adds the other half the
specification asks for: an append-only log of the execution events themselves, with
secrets redacted, failure counts, and a recovery suggestion the UI can offer.

Nothing here decides what the agent does. It only records and explains what happened.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

MASK = "***"
SECRET_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "groq_api_key",
        "token",
        "access_token",
        "secret",
        "password",
        "authorization",
    }
)
SECRET_PATTERNS = (
    re.compile(r"\bgsk_[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{8,}\b", re.IGNORECASE),
)


def redact(value):
    """Return a copy of `value` with obvious secrets masked, recursively."""
    if isinstance(value, dict):
        clean = {}
        for key, item in value.items():
            if str(key).lower() in SECRET_KEYS:
                clean[key] = MASK
            else:
                clean[key] = redact(item)
        return clean
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if isinstance(value, str):
        text = value
        for pattern in SECRET_PATTERNS:
            text = pattern.sub(MASK, text)
        return text
    return value


class RunLog:
    """An in-memory and optional JSONL log of UI-safe execution events."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.events: list[dict] = []

    # ---- writing ---------------------------------------------------------------

    def append(self, event: dict) -> dict:
        row = redact(dict(event))
        self.events.append(row)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, default=str, ensure_ascii=False) + "\n")
        return row

    def extend(self, events) -> None:
        for event in events:
            self.append(event)

    def clear(self) -> None:
        self.events.clear()
        if self.path is not None and self.path.exists():
            self.path.unlink()

    # ---- reading ---------------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path) -> "RunLog":
        log = cls(path)
        source = Path(path)
        if source.exists():
            for line in source.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    log.events.append(json.loads(line))
                except json.JSONDecodeError:
                    # A truncated final line should not take the demo down.
                    continue
        return log

    def of_type(self, *names: str) -> list[dict]:
        wanted = set(names)
        return [event for event in self.events if event.get("event") in wanted]

    def failures(self) -> list[dict]:
        return [
            event
            for event in self.events
            if event.get("event") in {"tool_failed", "tool_completed"}
            and event.get("ok") is False
        ]

    def retries(self) -> list[dict]:
        return self.of_type("tool_retry_started", "tool_retried")

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for event in self.events:
            name = str(event.get("event", "event"))
            counts[name] = counts.get(name, 0) + 1
        return counts

    def summary(self) -> dict:
        failures = self.failures()
        return {
            "events": len(self.events),
            "by_type": self.counts(),
            "failures": len(failures),
            "retries": len(self.retries()),
            "recovery": recovery_action(failures[-1]) if failures else None,
            "simulated": True,
        }


def recovery_action(failure: dict | None) -> dict:
    """A safe next step for a failed tool, phrased for an operator.

    The suggestion is deliberately advisory. It never retries a payment, a message or a
    booking on its own.
    """
    if not failure:
        return {
            "action": "none",
            "label": "Nothing failed; no recovery is needed.",
            "safe": True,
        }
    tool = str(failure.get("tool", ""))
    result = failure.get("result") or {}
    error = str(result.get("error", "")).lower() if isinstance(result, dict) else ""
    if tool in {"contact_cafe", "send_message", "get_conversation", "schedule_meeting"}:
        action, label = (
            "pick_contact",
            "Choose a known contact, then try the step again.",
        )
    elif tool in {"allocate_sponsor", "request_changes", "reject", "approve"}:
        action, label = (
            "review_plan",
            "Review the current plan and approval before retrying.",
        )
    elif "unknown" in error or "not found" in error or "no " in error:
        action, label = (
            "clarify",
            "Give the agent the missing name, offer or amount first.",
        )
    else:
        action, label = "retry", "Retry the last step; nothing external will be repeated."
    return {"action": action, "label": label, "tool": tool, "safe": True}


def is_secret_free(text: str) -> bool:
    """True when no known key pattern survives in `text`."""
    return redact(str(text)) == str(text)
