"""Deterministic business rules. No LLM, so the same quote always gets the same verdict."""
from src.event_spec import track_budget

ELIGIBLE = {"quoted", "approved_exception"}  # thread statuses that may enter a shortlist
SHORTLIST_SIZE = 3


def quote_flags(quote: dict, event: dict, track: str, rulings: dict | None = None) -> list[str]:
    """Which rules this quote breaks. An empty list means it is clean.

    `rulings` is the operator's stored permission for this event, if any. It can raise the
    advance limit and allow a stated overage; it never tightens the event's own rules.
    """
    limits = {**event.get("standing_rulings", {}), **(rulings or {})}
    flags = []
    # Compare totals (price x people), so we never divide and never touch floats.
    tolerance = limits.get("over_budget_tolerance_inr", 0)
    if quote["price_per_head"] * event["people"] > track_budget(event, track) + tolerance:
        flags.append("over_budget")
    advance = quote.get("advance_pct")
    limit = limits.get("max_advance_pct")
    if advance is not None and limit is not None and advance > limit:
        flags.append("advance_above_limit")
    return flags


def rank_quotes(quotes: list[dict]) -> list[dict]:
    """Cheapest first. Ties go to the smaller advance, then to the vendor id."""
    return sorted(
        quotes, key=lambda q: (q["price_per_head"], q["advance_pct"] or 0, q["vendor_id"])
    )


def shortlist(quotes: list[dict], size: int = SHORTLIST_SIZE) -> list[dict]:
    return rank_quotes(quotes)[:size]


def track_flags(quotes: list[dict]) -> list[str]:
    """Track-level rule breaks: too few vendors left to compare."""
    if len(quotes) == 0:
        return ["no_vendors_left"]
    if len(quotes) == 1:
        return ["only_one_vendor_left"]
    return []
