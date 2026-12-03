"""Rank cafes for a sponsorship approach. Deterministic code, never an LLM.

The score is deliberately made of named parts, because the question a reviewer asks is
"why this cafe?". Each part is small and explainable:

    interest      how many of the event's audience interests the cafe shares
    area          same area as the event, or a neighbouring one
    past_sponsor  has sponsored something before
    budget        can its range reach the event's sponsorship target
    reach         footfall, a rough proxy for how many people see the logo

A cafe that cannot reach the target is not a serious target for this event: every such
cafe sorts after every cafe that can, whatever its other scores. That is a gate, not a
penalty, so "cannot afford it" cannot be outvoted by "shares three interests".
"""

NEIGHBOURS = {
    "north": {"central", "east"},
    "east": {"north", "south"},
    "south": {"east", "west"},
    "west": {"south", "north"},
    "central": {"north", "south", "east", "west"},
}


def _area_score(event_area: str | None, cafe_area: str) -> int:
    if not event_area:
        return 0
    if cafe_area == event_area:
        return 6
    return 3 if cafe_area in NEIGHBOURS.get(event_area, set()) else 0


def score_cafe(event: dict, cafe: dict) -> dict:
    """The named components, the total, and whether the cafe can reach the target."""
    target = event.get("sponsorship_target_inr", 0)
    wanted = set(event.get("audience_interests", []))
    shared = sorted(wanted & set(cafe.get("interests", [])))
    high = max(cafe["budget_range"])

    components = {
        "interest": len(shared) * 4,
        "area": _area_score(event.get("area"), cafe["area"]),
        "past_sponsor": 5 if cafe.get("past_sponsor") else 0,
        "budget": 8 if target > 0 and high >= target else 0,
        "reach": min(10, cafe.get("footfall", 0) // 200),
    }
    return {
        "score": sum(components.values()),
        "components": components,
        "shared_interests": shared,
        "reaches_target": target <= 0 or high >= target,
    }


def rank_cafes(event: dict, cafes: list[dict], limit: int = 5) -> list[dict]:
    """Best first. Ties go to footfall, then cafe_id, so a rerun is identical."""
    scored = [{**cafe, **score_cafe(event, cafe)} for cafe in cafes]
    scored.sort(
        key=lambda cafe: (
            not cafe["reaches_target"],  # False (can reach) sorts before True
            -cafe["score"],
            -cafe["footfall"],
            cafe["cafe_id"],
        )
    )
    return scored[:limit]


def explain(ranked: list[dict]) -> list[str]:
    """One line per cafe, naming every component. This is what the log prints."""
    lines = []
    for position, cafe in enumerate(ranked, 1):
        parts = ", ".join(f"{name}={value}" for name, value in cafe["components"].items())
        gate = "" if cafe["reaches_target"] else " (below target)"
        lines.append(f"{position}. {cafe['cafe_id']} {cafe['name']}: {parts}{gate}")
    return lines
