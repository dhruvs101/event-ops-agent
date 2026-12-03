"""Operator rulings: what a human allowed once, remembered for every later thread.

A ruling is long-term memory, so it lives in the Store, not in a thread's checkpoint. The
thread that caused the ruling may finish; the ruling still applies to the next vendor in
the same event. A different event has its own namespace and is unaffected.
"""
from src.rules import quote_flags

NAMESPACE = "rulings"
KEY = "current"
ALLOWED = {"max_advance_pct", "over_budget_tolerance_inr"}


def load(store, event_name: str) -> dict:
    """The rulings recorded for this event, or an empty dict."""
    item = store.get((NAMESPACE, event_name), KEY)
    return dict(item.value) if item is not None else {}


def record(store, event_name: str, ruling: dict) -> dict:
    """Merge a ruling into the event's rulings. A ruling only loosens a limit.

    Accepting a 40% advance must not lower an earlier 50% ruling, and accepting a Rs 500
    overage must not lower an earlier Rs 800 tolerance. Returns the new ruling set.
    """
    unknown = set(ruling) - ALLOWED
    if unknown:
        raise ValueError(f"unknown ruling keys: {sorted(unknown)}")
    if "max_advance_pct" in ruling and not 0 <= ruling["max_advance_pct"] <= 100:
        raise ValueError("max_advance_pct must be between 0 and 100")
    if "over_budget_tolerance_inr" in ruling and ruling["over_budget_tolerance_inr"] < 0:
        raise ValueError("over_budget_tolerance_inr cannot be negative")

    current = load(store, event_name)
    for key, value in ruling.items():
        # A ruling is a permission, not a restriction: keep the larger number.
        current[key] = max(current.get(key, value), value)
    store.put((NAMESPACE, event_name), KEY, current)
    return current


def effective_rulings(event: dict, stored: dict | None = None) -> dict:
    """The event's standing rulings with the operator's stored rulings on top."""
    merged = dict(event.get("standing_rulings", {}))
    merged.update(stored or {})
    return merged


def apply(
    store, event_name: str, flags: list[str], *, quote=None, event=None, track=None
) -> list[str]:
    """Which of these flags a stored ruling clears.

    With quote, event and track, the answer is exact: re-run the rules under the merged
    limits and see what survives. Without that context, clear by class, which is only safe
    for display. Callers that decide money should pass the context.
    """
    stored = load(store, event_name)
    if not stored:
        return []
    if quote is not None and event is not None and track is not None:
        merged_event = {**event, "standing_rulings": effective_rulings(event, stored)}
        still_flagged = set(quote_flags(quote, merged_event, track))
        return [flag for flag in flags if flag not in still_flagged]

    cleared = []
    if "max_advance_pct" in stored and "advance_above_limit" in flags:
        cleared.append("advance_above_limit")
    if "over_budget_tolerance_inr" in stored and "over_budget" in flags:
        cleared.append("over_budget")
    return cleared
