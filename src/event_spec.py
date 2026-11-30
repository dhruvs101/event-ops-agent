"""Load and validate the event spec, and do the budget arithmetic in plain code."""
import json
from pathlib import Path

REQUIRED_KEYS = {"name", "people", "budget_inr", "date", "budget_shares", "standing_rulings"}


def load_event(path: str = "spec/event.json") -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = REQUIRED_KEYS - data.keys()
    if missing:
        raise ValueError(f"event spec missing keys: {sorted(missing)}")
    if abs(sum(data["budget_shares"].values()) - 1.0) > 1e-9:
        raise ValueError("budget_shares must add up to 1.0")
    return data


def track_budget(event: dict, track: str) -> int:
    """Rupees a track may spend. Deterministic code, never LLM math."""
    return round(event["budget_inr"] * event["budget_shares"][track])
