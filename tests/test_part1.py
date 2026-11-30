import pytest

from src.event_spec import load_event, track_budget
from src.personas import Persona, personas_for


def test_track_budgets_add_up_to_total():
    event = load_event("spec/event.json")
    total = sum(track_budget(event, t) for t in event["budget_shares"])
    assert total == event["budget_inr"]


def test_catering_budget_is_22000():
    event = load_event("spec/event.json")
    assert track_budget(event, "catering") == 22000


def test_catering_has_five_vendors_one_scripted():
    vendors = personas_for("catering")
    assert len(vendors) == 5
    assert [v.uses_llm for v in vendors].count(False) == 1


def test_unknown_temperament_is_rejected():
    with pytest.raises(ValueError):
        Persona("x", "X", "catering", "grumpy", 100, 10, 0)
