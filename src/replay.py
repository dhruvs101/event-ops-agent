"""Part 18: seeded replay scenarios with recorded execution events.

Replay is the default demo mode. A scenario is a fixed event, a fixed directory fixture,
scripted counterparties and a list of instructions. Running it offline always produces
the same conversation, the same recorded events and the same money, so a recruiter
walkthrough and an acceptance test see the same thing.

The scenario can also be saved as JSON. That file is a replay artefact, not business
state: it carries the event context and the UI-safe events that were observed, never a
model key or a private counterparty limit.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

from src import observability
from src.counterparty import CounterpartyProfile
from src.operator import EventContext, OperatorAgent

SCENARIO_VERSION = 1

CAMPUS_FEST_EVENT = {
    "name": "Campus Fest",
    "people": 500,
    "budget_inr": 200000,
    "date": "2026-12-20",
    "budget_shares": {"catering": 0.55, "decor_goodies": 0.30, "reserve": 0.15},
    "sponsorship_target_inr": 50000,
    "sponsorship_min_inr": 10000,
    "sponsorship_required_stalls": 3,
    "sponsorship_allocation_mode": "flexible",
    "sponsorship_package": "stall placement, event promotion and logo visibility",
    "audience_interests": ["students", "technology", "career"],
    "area": "north",
    "standing_rulings": {"max_advance_pct": 30},
}

CAMPUS_FEST_CAFES = (
    {
        "cafe_id": "cafe_01",
        "name": "Campus Brew",
        "area": "north",
        "footfall": 1200,
        "interests": ["students", "technology"],
        "past_sponsor": False,
        "budget_range": [10000, 30000],
    },
    {
        "cafe_id": "cafe_02",
        "name": "North Bean",
        "area": "north",
        "footfall": 900,
        "interests": ["students", "career"],
        "past_sponsor": False,
        "budget_range": [8000, 24000],
    },
    {
        "cafe_id": "cafe_03",
        "name": "Study Grind",
        "area": "north",
        "footfall": 700,
        "interests": ["students", "technology"],
        "past_sponsor": False,
        "budget_range": [6000, 18000],
    },
)

CAMPUS_FEST_PROFILES = {
    "cafe_01": CounterpartyProfile(
        "cafe_01",
        "Campus Brew",
        kind="cafe",
        persona="cautious_cafe",
        open_inr=20000,
        floor_inr=10000,
        ceiling_inr=30000,
        deliverables=("stall placement", "logo visibility"),
        seed=1,
    ),
    "cafe_02": CounterpartyProfile(
        "cafe_02",
        "North Bean",
        kind="cafe",
        persona="cautious_cafe",
        open_inr=17000,
        floor_inr=8000,
        ceiling_inr=24000,
        deliverables=("stall placement", "logo visibility"),
        seed=2,
    ),
    "cafe_03": CounterpartyProfile(
        "cafe_03",
        "Study Grind",
        kind="cafe",
        persona="cautious_cafe",
        open_inr=13000,
        floor_inr=6000,
        ceiling_inr=18000,
        deliverables=("stall placement", "logo visibility"),
        seed=3,
    ),
}


def campus_fest_steps() -> tuple[str, ...]:
    """The fixed instruction list for the Campus Fest replay."""
    steps = ["Set a Rs 50,000 target across 3 stalls.", "Find 3 cafes."]
    for name in ("Campus Brew", "North Bean", "Study Grind"):
        steps.extend(
            [
                f"Contact {name}.",
                "Check replies.",
                f"Tell {name} that 500 students over two days, with a stall and logo visibility.",
                "Check replies.",
                f"Tell {name} that electricity and furniture are included.",
                "Check replies.",
                "Allocate the top offer.",
                "Approve.",
            ]
        )
    steps.append("Show status.")
    return tuple(steps)


@dataclass(frozen=True)
class Scenario:
    key: str
    title: str
    event: dict
    cafes: tuple[dict, ...]
    steps: tuple[str, ...]
    profiles: dict = field(default_factory=dict, compare=False)
    expected: dict = field(default_factory=dict)

    def agent(self, *, event_log=None) -> OperatorAgent:
        return OperatorAgent(
            EventContext.from_event(copy.deepcopy(self.event)),
            cafes=[copy.deepcopy(cafe) for cafe in self.cafes],
            counterparties=dict(self.profiles),
            event_log=event_log,
        )


@dataclass
class ReplayRun:
    scenario: Scenario
    context: EventContext
    events: list[dict]
    replies: list[dict]
    agent: OperatorAgent | None = field(default=None, repr=False)

    # ---- inspection ------------------------------------------------------------

    @property
    def summary(self) -> dict:
        return self.context.status_summary()["objective"]

    @property
    def event_names(self) -> list[str]:
        return [str(event.get("event")) for event in self.events]

    def matches_expected(self) -> bool:
        actual = self.summary
        return all(actual.get(key) == value for key, value in self.scenario.expected.items())

    def mismatch(self) -> dict:
        actual = self.summary
        return {
            key: {"expected": value, "actual": actual.get(key)}
            for key, value in self.scenario.expected.items()
            if actual.get(key) != value
        }

    def playback(self) -> list[str]:
        return [
            f"{event.get('event')} (day {event.get('day')}): "
            f"{_event_detail(event)}"
            for event in self.events
        ]

    # ---- persistence -----------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "version": SCENARIO_VERSION,
            "scenario": self.scenario.key,
            "title": self.scenario.title,
            "expected": copy.deepcopy(self.scenario.expected),
            "actual": copy.deepcopy(self.summary),
            "matches_expected": self.matches_expected(),
            "replies": copy.deepcopy(self.replies),
            "events": observability.redact(copy.deepcopy(self.events)),
            "context": self.context.to_dict(),
            "simulated": True,
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, default=str, ensure_ascii=False),
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: str | Path, scenario: Scenario | None = None) -> dict:
        """Load a saved replay artefact. Kept as data; no agent is recreated."""
        return json.loads(Path(path).read_text(encoding="utf-8"))


def _event_detail(event: dict) -> str:
    kind = event.get("event")
    if kind in {"task_started", "task_completed"}:
        return str(event.get("instruction") or event.get("status") or "")[:120]
    if kind in {"node_started", "node_completed", "tool_requested", "tool_completed"}:
        return str(event.get("tool", ""))
    if kind in {"message_sent", "message_received"}:
        return str(event.get("name", ""))
    if kind == "constraint_updated":
        after = event.get("after") or {}
        return f"target {after.get('target_inr')} across {after.get('required_stalls')} stalls"
    if kind == "ledger_updated":
        return f"confirmed {event.get('confirmed_inr')} tentative {event.get('tentative_inr')}"
    if kind == "approval_requested":
        return str((event.get("approval") or {}).get("summary", ""))
    return ""


def run_scenario(
    scenario: Scenario | None = None,
    *,
    on_event=None,
    event_log=None,
) -> ReplayRun:
    """Run a seeded scenario offline and return its state plus recorded events."""
    scenario = scenario or CAMPUS_FEST
    log = event_log if event_log is not None else observability.RunLog()
    agent = scenario.agent(event_log=log)
    events: list[dict] = []
    replies: list[dict] = []

    def observe(event: dict) -> None:
        events.append(copy.deepcopy(event))
        if on_event is not None:
            on_event(event)

    for instruction in scenario.steps:
        reply = agent.handle(instruction, on_event=observe)
        replies.append(
            {
                "instruction": instruction,
                "message": reply.message,
                "intents": [intent.summary_row() for intent in reply.intents],
                "status": reply.status,
                "pending": reply.pending,
                "simulated": True,
            }
        )
    return ReplayRun(
        scenario=scenario,
        context=agent.context,
        events=events,
        replies=replies,
        agent=agent,
    )


def compare_runs(first: ReplayRun, second: ReplayRun) -> dict:
    """A deterministic replay check: event names and payloads must match exactly."""
    left = observability.redact(first.events)
    right = observability.redact(second.events)
    return {
        "same_events": left == right,
        "same_summary": first.summary == second.summary,
        "same_event_count": len(first.events) == len(second.events),
        "same_messages": [row["message"] for row in first.replies]
        == [row["message"] for row in second.replies],
    }


CAMPUS_FEST = Scenario(
    key="campus-fest",
    title="Campus Fest: Rs 50,000 across three stalls",
    event=CAMPUS_FEST_EVENT,
    cafes=CAMPUS_FEST_CAFES,
    steps=campus_fest_steps(),
    profiles=CAMPUS_FEST_PROFILES,
    expected={
        "target_inr": 50000,
        "required_stalls": 3,
        "confirmed_inr": 50000,
        "tentative_inr": 0,
        "shortfall_inr": 0,
        "slots_filled": 3,
        "slots_open": 0,
        "slot_status": "filled",
        "revenue_status": "met",
    },
)

SCENARIOS = {scenario.key: scenario for scenario in (CAMPUS_FEST,)}


def get_scenario(key: str = "campus-fest") -> Scenario:
    try:
        return SCENARIOS[key]
    except KeyError as exc:
        raise KeyError(f"unknown replay scenario {key!r}") from exc
