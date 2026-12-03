"""Load the mock cafe directory and reject a file that cannot be ranked.

The directory is data, not code: a real sponsorship list would come from a CRM or an API.
Keeping it in one small loader means the discovery rules never depend on where the list
came from.
"""
import json
from pathlib import Path

REQUIRED = {"cafe_id", "name", "area", "footfall", "interests", "past_sponsor", "budget_range"}
AREAS = {"north", "south", "east", "west", "central"}


def validate_cafes(cafes: list[dict]) -> None:
    if not isinstance(cafes, list) or not cafes:
        raise ValueError("the cafe directory must be a non-empty list")
    seen = set()
    for cafe in cafes:
        missing = REQUIRED - cafe.keys()
        if missing:
            raise ValueError(f"cafe {cafe.get('cafe_id', '?')} is missing: {sorted(missing)}")
        cafe_id = cafe["cafe_id"]
        if cafe_id in seen:
            raise ValueError(f"duplicate cafe_id: {cafe_id}")
        seen.add(cafe_id)
        if cafe["area"] not in AREAS:
            raise ValueError(f"{cafe_id}: unknown area {cafe['area']!r}")
        if not isinstance(cafe["footfall"], int) or cafe["footfall"] < 0:
            raise ValueError(f"{cafe_id}: footfall must be a whole number, zero or more")
        if not isinstance(cafe["past_sponsor"], bool):
            raise ValueError(f"{cafe_id}: past_sponsor must be true or false")
        low, high = cafe["budget_range"]
        if low < 0 or high < low:
            raise ValueError(f"{cafe_id}: budget_range must be [low, high] with 0 <= low <= high")


def load_cafes(path: str = "data/cafes.json") -> list[dict]:
    cafes = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_cafes(cafes)
    return cafes
