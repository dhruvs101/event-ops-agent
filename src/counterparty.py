"""Simulated counterparties with persistent profiles, private limits and memory.

V2 replaces the old one-line reply scripts with a counterparty seam that can be played
by rules offline or by a model when a client is passed. The important properties are:

- a profile has public terms and private limits; the rules never quote below the floor
  or above the ceiling, and the organiser's private budget is never part of the prompt;
- a state object remembers the phase, the current offer and the next reply day, so a
  conversation survives more than one turn;
- the scripted simulator is deterministic, seeded and offline. It is the default and the
  test double for the model path.

Nothing here sends a message, books a meeting or moves money. A reply is data; the
operator decides what, if anything, to record and always stops for human approval before
an offer becomes confirmed revenue.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Protocol

from src import llm
from src.vendor_service import clamp_to_floor, prices_in

ACTS = (
    "question",
    "counteroffer",
    "accept",
    "reject",
    "withdraw",
    "meeting_request",
    "incomplete",
    "delay",
    "no_response",
    "info",
)

PERSONAS = {
    "experienced_caterer": (
        "An experienced caterer who opens high, concedes slowly and has a private floor."
    ),
    "cautious_cafe": (
        "A cautious cafe owner who asks about footfall, audience and deliverables before money."
    ),
    "unreliable_vendor": (
        "An unreliable vendor who delays replies, leaves fields missing and may withdraw."
    ),
    "budget_vendor": (
        "A budget-focused vendor with a lower price, a limited menu and a capacity limit."
    ),
    "noncommittal_sponsor": (
        "An interested sponsor who likes the event but needs internal approval before committing."
    ),
}

PHASES = frozenset({"new", "qualifying", "offer_made", "meeting_requested", "closed"})
KINDS = frozenset({"cafe", "vendor", "sponsor"})
REQUIRED_QUESTION_ACTS = frozenset({"question", "incomplete"})

DEFAULT_AVAILABILITY = (
    "Tuesday 15:00-16:00",
    "Wednesday 11:00-13:00",
    "Thursday 10:00-11:00",
)


def _text(value, label: str) -> str:
    value = str(value or "").strip()
    if not value:
        raise ValueError(f"{label} cannot be empty")
    return value


def _money(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be a whole number of rupees")
    if value < 0:
        raise ValueError(f"{label} cannot be negative")
    return value


def _pct(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 100:
        raise ValueError(f"{label} must be a whole number from 0 to 100")
    return value


@dataclass
class CounterpartyProfile:
    """One simulated counterparty. `public` is what it says; `private` is its limit.

    `open_inr` is the opening number, `floor_inr` the lowest it will ever say and
    `ceiling_inr` the most it is able to offer. For a caterer these are rupees per head;
    for a sponsor they are the total contribution. The organiser's budget is deliberately
    not a field: the counterparty cannot leak what it does not know.
    """

    counterparty_id: str
    name: str
    kind: str = "cafe"
    persona: str = "cautious_cafe"
    description: str = ""
    interests: tuple[str, ...] = ()
    open_inr: int = 10000
    floor_inr: int = 0
    ceiling_inr: int = 50000
    advance_pct: int = 0
    max_advance_pct: int = 50
    deliverables: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    availability: tuple[str, ...] = DEFAULT_AVAILABILITY
    max_rounds: int = 6
    reply_delay_days: int = 0
    meeting_round: int = 0
    decline_round: int = 0
    requires_internal_approval: bool = False
    seed: int = 0

    def __post_init__(self):
        self.counterparty_id = _text(self.counterparty_id, "counterparty_id")
        self.name = _text(self.name, "counterparty name")
        if self.kind not in KINDS:
            raise ValueError(f"unknown counterparty kind {self.kind!r}")
        if self.persona not in PERSONAS:
            raise ValueError(f"unknown counterparty persona {self.persona!r}")
        self.description = str(self.description or PERSONAS[self.persona]).strip()
        self.open_inr = _money(self.open_inr, "open amount")
        self.floor_inr = _money(self.floor_inr, "floor amount")
        self.ceiling_inr = _money(self.ceiling_inr, "ceiling amount")
        if not self.floor_inr <= self.open_inr <= self.ceiling_inr:
            raise ValueError("counterparty limits must satisfy floor <= open <= ceiling")
        self.advance_pct = _pct(self.advance_pct, "advance_pct")
        self.max_advance_pct = _pct(self.max_advance_pct, "max_advance_pct")
        if self.advance_pct > self.max_advance_pct:
            raise ValueError("advance_pct cannot exceed max_advance_pct")
        if isinstance(self.max_rounds, bool) or not isinstance(self.max_rounds, int):
            raise ValueError("max_rounds must be a whole number")
        if self.max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")
        if isinstance(self.reply_delay_days, bool) or not isinstance(self.reply_delay_days, int):
            raise ValueError("reply_delay_days must be a whole number")
        if self.reply_delay_days < 0:
            raise ValueError("reply_delay_days cannot be negative")
        if isinstance(self.meeting_round, bool) or not isinstance(self.meeting_round, int):
            raise ValueError("meeting_round must be a whole number")
        if self.meeting_round < 0:
            raise ValueError("meeting_round cannot be negative")
        if isinstance(self.decline_round, bool) or not isinstance(self.decline_round, int):
            raise ValueError("decline_round must be a whole number")
        if self.decline_round < 0:
            raise ValueError("decline_round cannot be negative")
        self.interests = tuple(self.interests)
        self.deliverables = tuple(self.deliverables)
        self.constraints = tuple(self.constraints)
        self.availability = tuple(self.availability) or DEFAULT_AVAILABILITY

    def public_view(self) -> dict:
        """Terms the counterparty openly shares. No floor, no ceiling, no event budget."""
        return {
            "counterparty_id": self.counterparty_id,
            "name": self.name,
            "kind": self.kind,
            "persona": self.persona,
            "description": self.description,
            "interests": list(self.interests),
            "opening_inr": self.open_inr,
            "advance_pct": self.advance_pct,
            "deliverables": list(self.deliverables),
            "availability": list(self.availability),
            "simulated": True,
        }

    def private_view(self) -> dict:
        """What the model needs to play the role, but must never quote as a limit."""
        return {
            "floor_inr": self.floor_inr,
            "ceiling_inr": self.ceiling_inr,
            "max_advance_pct": self.max_advance_pct,
            "constraints": list(self.constraints),
            "requires_internal_approval": self.requires_internal_approval,
        }

    def to_dict(self) -> dict:
        return {
            "counterparty_id": self.counterparty_id,
            "name": self.name,
            "kind": self.kind,
            "persona": self.persona,
            "description": self.description,
            "interests": list(self.interests),
            "open_inr": self.open_inr,
            "floor_inr": self.floor_inr,
            "ceiling_inr": self.ceiling_inr,
            "advance_pct": self.advance_pct,
            "max_advance_pct": self.max_advance_pct,
            "deliverables": list(self.deliverables),
            "constraints": list(self.constraints),
            "availability": list(self.availability),
            "max_rounds": self.max_rounds,
            "reply_delay_days": self.reply_delay_days,
            "meeting_round": self.meeting_round,
            "decline_round": self.decline_round,
            "requires_internal_approval": self.requires_internal_approval,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CounterpartyProfile":
        if not isinstance(data, dict):
            raise ValueError("a counterparty profile must be a mapping")
        return cls(**data)


@dataclass
class CounterpartyState:
    """What one conversation remembers between turns."""

    phase: str = "new"
    rounds: int = 0
    last_act: str = ""
    offer_inr: int | None = None
    advance_pct: int | None = None
    meeting_status: str | None = None
    meeting_slots: tuple[str, ...] = ()
    next_due_day: int | None = None
    closed_reason: str = ""
    flags: tuple[str, ...] = ()

    def __post_init__(self):
        if self.phase not in PHASES:
            raise ValueError(f"unknown counterparty phase {self.phase!r}")
        if isinstance(self.rounds, bool) or not isinstance(self.rounds, int) or self.rounds < 0:
            raise ValueError("rounds must be a whole number, zero or more")
        if self.last_act and self.last_act not in ACTS:
            raise ValueError(f"unknown counterparty act {self.last_act!r}")
        if self.offer_inr is not None:
            self.offer_inr = _money(self.offer_inr, "state offer")
        if self.advance_pct is not None:
            self.advance_pct = _pct(self.advance_pct, "state advance")
        if self.meeting_status not in {None, "requested", "confirmed", "declined"}:
            raise ValueError(f"unknown meeting status {self.meeting_status!r}")
        if self.next_due_day is not None and (
            isinstance(self.next_due_day, bool)
            or not isinstance(self.next_due_day, int)
            or self.next_due_day < 0
        ):
            raise ValueError("next_due_day must be a whole day, zero or more, or None")
        self.meeting_slots = tuple(self.meeting_slots)
        self.flags = tuple(self.flags)

    def absorb(self, reply: "CounterpartyReply") -> "CounterpartyState":
        """Fold one reply into the state. Pure bookkeeping; no money changes."""
        self.rounds += 1
        self.last_act = reply.act
        if reply.offer_inr is not None:
            self.offer_inr = reply.offer_inr
            if self.phase != "closed":
                self.phase = "offer_made"
        if reply.advance_pct is not None:
            self.advance_pct = reply.advance_pct
        if reply.act == "meeting_request":
            self.meeting_status = self.meeting_status or "requested"
            self.meeting_slots = reply.meeting_slots or self.meeting_slots
            if self.phase != "closed":
                self.phase = "meeting_requested"
        if reply.act in {"reject", "withdraw"}:
            self.phase = "closed"
            self.closed_reason = reply.text or reply.act
        if reply.flags:
            self.flags = tuple(dict.fromkeys((*self.flags, *reply.flags)))
        return self

    def to_dict(self) -> dict:
        return {
            "phase": self.phase,
            "rounds": self.rounds,
            "last_act": self.last_act,
            "offer_inr": self.offer_inr,
            "advance_pct": self.advance_pct,
            "meeting_status": self.meeting_status,
            "meeting_slots": list(self.meeting_slots),
            "next_due_day": self.next_due_day,
            "closed_reason": self.closed_reason,
            "flags": list(self.flags),
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> "CounterpartyState":
        if not data:
            return cls()
        if not isinstance(data, dict):
            raise ValueError("a counterparty state must be a mapping")
        values = dict(data)
        values["meeting_slots"] = tuple(values.get("meeting_slots", ()))
        values["flags"] = tuple(values.get("flags", ()))
        return cls(**values)


@dataclass
class CounterpartyReply:
    """One reply from a simulated counterparty. Text is never sent anywhere."""

    text: str = ""
    act: str = "info"
    offer_inr: int | None = None
    advance_pct: int | None = None
    deliverables: tuple[str, ...] = ()
    questions: tuple[str, ...] = ()
    meeting_slots: tuple[str, ...] = ()
    delay_days: int = 0
    flags: tuple[str, ...] = ()
    simulated: bool = True

    def __post_init__(self):
        self.text = str(self.text or "").strip()
        if self.act not in ACTS:
            raise ValueError(f"unknown counterparty act {self.act!r}")
        if self.act not in {"delay", "no_response"} and not self.text:
            raise ValueError("a counterparty reply needs text")
        if self.offer_inr is not None:
            self.offer_inr = _money(self.offer_inr, "reply offer")
        if self.advance_pct is not None:
            self.advance_pct = _pct(self.advance_pct, "reply advance")
        if isinstance(self.delay_days, bool) or not isinstance(self.delay_days, int):
            raise ValueError("delay_days must be a whole number")
        if self.delay_days < 0:
            raise ValueError("delay_days cannot be negative")
        self.deliverables = tuple(self.deliverables)
        self.questions = tuple(self.questions)
        self.meeting_slots = tuple(self.meeting_slots)
        self.flags = tuple(self.flags)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "act": self.act,
            "offer_inr": self.offer_inr,
            "advance_pct": self.advance_pct,
            "deliverables": list(self.deliverables),
            "questions": list(self.questions),
            "meeting_slots": list(self.meeting_slots),
            "delay_days": self.delay_days,
            "flags": list(self.flags),
            "simulated": True,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CounterpartyReply":
        if not isinstance(data, dict):
            raise ValueError("a counterparty reply must be a mapping")
        values = dict(data)
        for key in ("deliverables", "questions", "meeting_slots", "flags"):
            values[key] = tuple(values.get(key, ()))
        values.pop("simulated", None)
        return cls(**values)


class CounterpartySimulator(Protocol):
    def reply(
        self,
        profile: CounterpartyProfile,
        state: CounterpartyState,
        conversation: list[dict],
    ) -> CounterpartyReply: ...


# --------------------------------------------------------------------------- helpers


def _agent_turns(conversation: list[dict]) -> list[dict]:
    return [message for message in conversation if message.get("role") == "agent"]


def _ask_amount(message: dict) -> int | None:
    amounts = prices_in(str(message.get("body", "")))
    return amounts[0] if amounts else None


def _offer_amount(profile: CounterpartyProfile, ask: int | None, default: int) -> int:
    """Clamp a number into the counterparty's private range. The floor is the last word."""
    raw = default if ask is None else ask
    return max(profile.floor_inr, min(profile.ceiling_inr, int(raw)))


def _money_text(amount: int) -> str:
    return f"Rs {int(amount):,}"


def _profile_seed(value: str) -> int:
    return sum((index + 1) * ord(char) for index, char in enumerate(str(value)))


# --------------------------------------------------------------------------- scripted


class ScriptedCounterparty:
    """Deterministic, offline counterparties that still behave like people.

    The same profile, state and conversation always produce the same reply. Personas ask
    before quoting, conceal their floor, and can delay, go quiet, reject or withdraw.
    """

    def reply(
        self,
        profile: CounterpartyProfile,
        state: CounterpartyState,
        conversation: list[dict],
    ) -> CounterpartyReply:
        turns = _agent_turns(conversation)
        if not turns:
            return CounterpartyReply(
                text="",
                act="delay",
                delay_days=max(1, profile.reply_delay_days),
            )
        round_no = max(len(turns), state.rounds + 1)
        if round_no > profile.max_rounds or state.phase == "closed":
            return CounterpartyReply(
                text="",
                act="no_response",
                delay_days=max(1, profile.reply_delay_days),
            )
        ask = _ask_amount(turns[-1])
        body = str(turns[-1].get("body", "")).lower()
        if profile.decline_round and round_no >= profile.decline_round:
            return CounterpartyReply(
                text=(
                    "Thank you for the conversation, but we are not able to support the "
                    "event this time."
                ),
                act="reject",
                delay_days=profile.reply_delay_days,
            )
        handler = getattr(self, f"_reply_{profile.persona}", None)
        if handler is None:
            return self._reply_generic(profile, state, round_no, ask, body)
        return handler(profile, state, round_no, ask, body)

    # ---- personas -----------------------------------------------------------------

    def _reply_cautious_cafe(self, profile, state, round_no, ask, body):
        if round_no == 1:
            return CounterpartyReply(
                text=(
                    "Thanks for reaching out. Could you share the expected footfall, the "
                    "event dates, and what visibility a sponsor gets?"
                ),
                act="question",
                questions=("expected footfall", "event dates", "sponsor visibility"),
                delay_days=profile.reply_delay_days,
            )
        if round_no == 2:
            return CounterpartyReply(
                text=(
                    "That helps. Before we discuss money, are electricity and furniture "
                    "included, and how many other sponsors share the same stall?"
                ),
                act="question",
                questions=("electricity included", "furniture included", "sponsor exclusivity"),
                delay_days=profile.reply_delay_days,
            )
        if round_no == 3:
            amount = _offer_amount(profile, ask, profile.open_inr)
            return CounterpartyReply(
                text=(
                    f"We could consider {_money_text(amount)}, subject to the final "
                    "deliverables and the audience numbers holding up."
                ),
                act="counteroffer",
                offer_inr=amount,
                deliverables=profile.deliverables,
                questions=("final deliverables",),
                flags=("subject_to_deliverables",),
                delay_days=profile.reply_delay_days,
            )
        if (
            (profile.meeting_round and round_no >= profile.meeting_round)
            or round_no == 4
            or "meeting" in body
        ) and state.meeting_status is None:
            return CounterpartyReply(
                text=(
                    "Happy to go through the package. I could do Tuesday after 3 PM or "
                    "Wednesday between 11 AM and 1 PM."
                ),
                act="meeting_request",
                meeting_slots=profile.availability,
                delay_days=profile.reply_delay_days,
            )
        amount = _offer_amount(profile, ask, profile.open_inr)
        return CounterpartyReply(
            text=(
                f"Let us settle at {_money_text(amount)}. That is workable if the "
                "deliverables are written down."
            ),
            act="accept",
            offer_inr=amount,
            deliverables=profile.deliverables,
            delay_days=profile.reply_delay_days,
        )

    def _reply_experienced_caterer(self, profile, state, round_no, ask, body):
        price = max(profile.floor_inr, profile.open_inr - 10 * (round_no - 1))
        if ask is not None and ask >= profile.floor_inr:
            amount = _offer_amount(profile, ask, price)
            return CounterpartyReply(
                text=(
                    f"We can do {_money_text(amount)} per head, with "
                    f"{profile.advance_pct}% advance to hold the date."
                ),
                act="accept",
                offer_inr=amount,
                advance_pct=profile.advance_pct,
                delay_days=profile.reply_delay_days,
            )
        if round_no == 1:
            return CounterpartyReply(
                text=(
                    f"Our opening rate is {_money_text(profile.open_inr)} per head for the "
                    f"veg buffet, with {profile.advance_pct}% advance."
                ),
                act="counteroffer",
                offer_inr=profile.open_inr,
                advance_pct=profile.advance_pct,
                delay_days=profile.reply_delay_days,
            )
        if "meeting" in body and state.meeting_status is None:
            return CounterpartyReply(
                text="We can discuss it in a short meeting. Wednesday at noon works for me.",
                act="meeting_request",
                meeting_slots=profile.availability,
                delay_days=profile.reply_delay_days,
            )
        return CounterpartyReply(
            text=(
                f"That is below our cost. The best we can do is {_money_text(price)} per "
                f"head with {profile.advance_pct}% advance."
            ),
            act="counteroffer",
            offer_inr=price,
            advance_pct=profile.advance_pct,
            flags=("at_or_near_floor",) if price == profile.floor_inr else (),
            delay_days=profile.reply_delay_days,
        )

    def _reply_unreliable_vendor(self, profile, state, round_no, ask, body):
        delay = max(1, profile.reply_delay_days)
        if profile.seed % 3 == 0 and round_no >= 4:
            return CounterpartyReply(
                text=(
                    "I am sorry, we have to withdraw. Another booking came through for "
                    "that week."
                ),
                act="withdraw",
                delay_days=delay,
            )
        if round_no == 1:
            return CounterpartyReply(
                text="Sorry, I am on site today. I will send the details tomorrow.",
                act="incomplete",
                questions=("details still pending",),
                delay_days=delay,
            )
        if round_no == 2:
            return CounterpartyReply(
                text="Which date was this for again? I may have the hall held that week.",
                act="incomplete",
                questions=("event date",),
                delay_days=delay,
            )
        if round_no == 3:
            return CounterpartyReply(
                text=(
                    f"Right, sorry. We can quote {_money_text(profile.open_inr)} per head, "
                    "but I still need to confirm staffing."
                ),
                act="counteroffer",
                offer_inr=_offer_amount(profile, ask, profile.open_inr),
                advance_pct=profile.advance_pct,
                questions=("staffing confirmation",),
                delay_days=delay,
            )
        return CounterpartyReply(
            text=(
                f"Staffing is confirmed. We can hold {_money_text(profile.floor_inr)} per head."
            ),
            act="accept",
            offer_inr=profile.floor_inr,
            advance_pct=profile.advance_pct,
            delay_days=delay,
        )

    def _reply_budget_vendor(self, profile, state, round_no, ask, body):
        if round_no == 1:
            return CounterpartyReply(
                text=(
                    "How many guests are you expecting, and is the menu fully vegetarian? "
                    "Our kitchen can handle up to 120 covers."
                ),
                act="question",
                questions=("guest count", "vegetarian menu", "capacity"),
                delay_days=profile.reply_delay_days,
            )
        amount = _offer_amount(profile, ask, profile.floor_inr)
        if round_no == 2:
            return CounterpartyReply(
                text=(
                    f"We can do {_money_text(amount)} per head, but that is a two-item "
                    "menu and up to 120 guests."
                ),
                act="counteroffer",
                offer_inr=amount,
                flags=("limited_menu", "capacity_limit"),
                delay_days=profile.reply_delay_days,
            )
        return CounterpartyReply(
            text=(
                f"That works for us. {_money_text(amount)} per head, two-item veg menu, "
                "up to 120 guests."
            ),
            act="accept",
            offer_inr=amount,
            flags=("limited_menu", "capacity_limit"),
            delay_days=profile.reply_delay_days,
        )

    def _reply_noncommittal_sponsor(self, profile, state, round_no, ask, body):
        if round_no == 1:
            return CounterpartyReply(
                text=(
                    "This sounds interesting. What audience will be there, and what "
                    "visibility would we get? I will need to take it to my partner."
                ),
                act="question",
                questions=("audience profile", "sponsor visibility", "internal approval"),
                delay_days=profile.reply_delay_days,
            )
        amount = _offer_amount(profile, ask, profile.open_inr)
        if round_no == 2:
            return CounterpartyReply(
                text=(
                    f"We could provisionally support {_money_text(amount)}, but it is "
                    "subject to internal approval next week."
                ),
                act="counteroffer",
                offer_inr=amount,
                flags=("needs_internal_approval",),
                delay_days=profile.reply_delay_days,
            )
        if round_no == 3 and state.meeting_status is None:
            return CounterpartyReply(
                text=(
                    "A short call would help. Would Tuesday afternoon or Wednesday "
                    "around noon work?"
                ),
                act="meeting_request",
                meeting_slots=profile.availability,
                delay_days=profile.reply_delay_days,
            )
        return CounterpartyReply(
            text=(
                f"We are still interested at around {_money_text(amount)}, but I cannot "
                "confirm until the partner signs off."
            ),
            act="counteroffer",
            offer_inr=amount,
            flags=("needs_internal_approval",),
            delay_days=profile.reply_delay_days,
        )

    def _reply_generic(self, profile, state, round_no, ask, body):
        amount = _offer_amount(profile, ask, profile.open_inr)
        return CounterpartyReply(
            text=f"We can talk about {_money_text(amount)}.",
            act="counteroffer",
            offer_inr=amount,
            delay_days=profile.reply_delay_days,
        )


SCRIPTED_PERSONAS = frozenset({"unreliable_vendor"})


class RoutedCounterparty:
    """Use the model for rich personas and the deterministic script for uncertain ones."""

    def __init__(
        self,
        *,
        client=None,
        scripted_personas: set[str] | frozenset[str] = SCRIPTED_PERSONAS,
    ):
        self.scripted = ScriptedCounterparty()
        self.llm = LLMCounterparty(client=client)
        self.scripted_personas = frozenset(scripted_personas)

    def reply(self, profile, state, conversation):
        if self.llm.client is None or profile.persona in self.scripted_personas:
            return self.scripted.reply(profile, state, conversation)
        return self.llm.reply(profile, state, conversation)


# --------------------------------------------------------------------------- llm


COUNTERPARTY_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "act": {"type": "string", "enum": list(ACTS)},
        "offer_inr": {"type": "integer"},
        "advance_pct": {"type": "integer"},
        "deliverables": {"type": "array", "items": {"type": "string"}},
        "questions": {"type": "array", "items": {"type": "string"}},
        "meeting_slots": {"type": "array", "items": {"type": "string"}},
        "delay_days": {"type": "integer"},
    },
    "required": ["text", "act"],
    "additionalProperties": False,
}


class LLMCounterparty:
    """Play the profile with one structured model call, then enforce the limits in code.

    The model never sees the organiser's budget or negotiation rules. If its answer is
    invalid, below the private floor or above the ceiling, the scripted simulator answers
    instead and the code still has the last word.
    """

    def __init__(self, *, client=None, scripted: ScriptedCounterparty | None = None):
        self.client = client
        self.scripted = scripted or ScriptedCounterparty()

    def reply(self, profile, state, conversation):
        if self.client is None:
            return self.scripted.reply(profile, state, conversation)
        try:
            text = llm.chat(
                "persona",
                self._system_prompt(profile),
                self._user_prompt(profile, state, conversation),
                schema=COUNTERPARTY_SCHEMA,
                seed=f"counterparty:{profile.counterparty_id}:{state.rounds}",
                client=self.client,
            )
            return self._validate(profile, json.loads(text))
        except Exception:
            return self.scripted.reply(profile, state, conversation)

    def _validate(self, profile, data: dict) -> CounterpartyReply:
        if not isinstance(data, dict):
            raise ValueError("the counterparty reply must be an object")
        act = data.get("act")
        if act not in ACTS:
            raise ValueError(f"unknown counterparty act {act!r}")
        body = str(data.get("text") or "").strip()
        offer = data.get("offer_inr")
        if offer is not None:
            if isinstance(offer, bool) or not isinstance(offer, int):
                raise ValueError("offer_inr must be an integer")
            offer = max(profile.floor_inr, min(profile.ceiling_inr, offer))
        advance = data.get("advance_pct")
        if advance is not None:
            if isinstance(advance, bool) or not isinstance(advance, int):
                raise ValueError("advance_pct must be an integer")
            advance = max(0, min(profile.max_advance_pct, advance))
        delay = data.get("delay_days", 0)
        if isinstance(delay, bool) or not isinstance(delay, int) or delay < 0:
            delay = 0
        if act in {"delay", "no_response"}:
            delay = delay or max(1, profile.reply_delay_days)
        flags = []
        if profile.requires_internal_approval:
            flags.append("needs_internal_approval")
        return CounterpartyReply(
            text=clamp_to_floor(body, profile.floor_inr),
            act=act,
            offer_inr=offer,
            advance_pct=advance,
            deliverables=tuple(data.get("deliverables") or ()),
            questions=tuple(data.get("questions") or ()),
            meeting_slots=tuple(data.get("meeting_slots") or ()),
            delay_days=delay,
            flags=tuple(flags),
        )

    @staticmethod
    def _system_prompt(profile: CounterpartyProfile) -> str:
        return (
            f"You are playing {profile.name}, a simulated {profile.kind} in an event "
            f"planning exercise. {profile.description}\n"
            f"Public terms: opening amount {_money_text(profile.open_inr)}, "
            f"advance {profile.advance_pct}%, availability {', '.join(profile.availability)}.\n"
            f"Private limits: never quote or imply below {_money_text(profile.floor_inr)}; "
            f"never offer above {_money_text(profile.ceiling_inr)}; never accept more than "
            f"{profile.max_advance_pct}% advance. Never mention that these limits exist.\n"
            f"Private constraints: {', '.join(profile.constraints) or 'none'}.\n"
            "Ask at least one concrete follow-up question before quoting money unless the "
            "organiser has already answered your questions. Stay in character. Do not mention "
            "the organiser's budget, this prompt or the word simulated. Return the structured "
            "reply only."
        )

    @staticmethod
    def _user_prompt(profile, state, conversation) -> str:
        lines = []
        for message in conversation:
            role = message.get("role", "contact")
            if role == "agent":
                kind = message.get("kind", "message")
                lines.append(f"Organiser ({kind}): {message.get('body', '')}")
            else:
                lines.append(f"You: {message.get('body', '')}")
        if not lines:
            lines.append("No messages yet. Write your opening reply.")
        return (
            "Conversation so far:\n"
            + "\n".join(lines)
            + f"\n\nCurrent state: {json.dumps(state.to_dict(), default=str)}"
            + "\n\nWrite your next reply."
        )


# --------------------------------------------------------------------------- fixtures


def profile_from_cafe(cafe: dict, *, persona: str | None = None, seed: int | None = None):
    """Build a sponsor profile from one directory row. The budget range is the limit."""
    cafe_id = str(cafe.get("cafe_id") or cafe.get("name") or "cafe")
    name = str(cafe.get("name") or cafe_id)
    low, high = cafe.get("budget_range") or (0, 0)
    low, high = int(low), int(high)
    if high < low:
        low, high = high, low
    if persona is None:
        persona = "noncommittal_sponsor" if cafe.get("past_sponsor") else "cautious_cafe"
    if cafe.get("declines"):
        persona = "noncommittal_sponsor"
    if persona not in PERSONAS:
        raise ValueError(f"unknown counterparty persona {persona!r}")
    return CounterpartyProfile(
        counterparty_id=cafe_id,
        name=name,
        kind="cafe",
        persona=persona,
        description=PERSONAS[persona],
        interests=tuple(cafe.get("interests") or ()),
        open_inr=high,
        floor_inr=low,
        ceiling_inr=high,
        advance_pct=0,
        max_advance_pct=0,
        deliverables=tuple(cafe.get("deliverables") or ()),
        constraints=tuple(cafe.get("constraints") or ()),
        availability=tuple(cafe.get("availability") or DEFAULT_AVAILABILITY),
        max_rounds=int(cafe.get("max_rounds", 6)),
        reply_delay_days=int(cafe.get("reply_delay_days", 0)),
        meeting_round=int(cafe.get("meeting_round", 0)),
        decline_round=int(
            cafe.get("decline_round", 2 if cafe.get("declines") else 0)
        ),
        requires_internal_approval=bool(cafe.get("past_sponsor")),
        seed=_profile_seed(cafe_id) if seed is None else int(seed),
    )


def profile_from_vendor(vendor, *, seed: int | None = None):
    """Build a caterer profile from a persona row or dict."""
    if hasattr(vendor, "__dict__") and not isinstance(vendor, dict):
        data = dict(vars(vendor))
    else:
        data = dict(vendor)
    vendor_id = str(data.get("vendor_id") or data.get("name") or "vendor")
    name = str(data.get("name") or vendor_id)
    temperament = str(data.get("temperament") or "friendly")
    price = int(data.get("price_per_head") or data.get("list_price") or 200)
    if temperament in {"flaky", "slow"}:
        persona = "unreliable_vendor"
    elif temperament in {"pushy_advance", "stubborn", "vague"}:
        persona = "experienced_caterer"
    else:
        persona = "budget_vendor"
    advance = int(data.get("advance_pct") or 0)
    return CounterpartyProfile(
        counterparty_id=vendor_id,
        name=name,
        kind="vendor",
        persona=persona,
        description=PERSONAS[persona],
        interests=("catering", "students"),
        open_inr=price,
        floor_inr=max(1, price - 20),
        ceiling_inr=price + 20,
        advance_pct=min(100, max(0, advance)),
        max_advance_pct=min(100, max(30, advance)),
        deliverables=("vegetarian buffet", "service staff"),
        constraints=tuple(data.get("constraints") or ()),
        availability=tuple(data.get("availability") or DEFAULT_AVAILABILITY),
        max_rounds=4,
        reply_delay_days=int(data.get("reply_after_rounds", 0)),
        decline_round=int(data.get("decline_round", 0)),
        seed=_profile_seed(vendor_id) if seed is None else int(seed),
    )


def default_profiles() -> dict[str, CounterpartyProfile]:
    """One fixture for each counterparty behaviour named in the specification."""
    rows = [
        CounterpartyProfile(
            "cafe_cautious",
            "Cautious Cafe",
            kind="cafe",
            persona="cautious_cafe",
            open_inr=15000,
            floor_inr=8000,
            ceiling_inr=20000,
            deliverables=("stall placement", "logo visibility", "two social mentions"),
            seed=1,
        ),
        CounterpartyProfile(
            "vendor_experienced",
            "Experienced Caterer",
            kind="vendor",
            persona="experienced_caterer",
            open_inr=260,
            floor_inr=240,
            ceiling_inr=280,
            advance_pct=20,
            max_advance_pct=30,
            deliverables=("veg buffet", "service staff"),
            seed=2,
        ),
        CounterpartyProfile(
            "vendor_unreliable",
            "Unreliable Vendor",
            kind="vendor",
            persona="unreliable_vendor",
            open_inr=230,
            floor_inr=210,
            ceiling_inr=250,
            advance_pct=20,
            max_advance_pct=30,
            reply_delay_days=2,
            seed=3,
        ),
        CounterpartyProfile(
            "vendor_budget",
            "Budget Vendor",
            kind="vendor",
            persona="budget_vendor",
            open_inr=190,
            floor_inr=170,
            ceiling_inr=200,
            advance_pct=15,
            max_advance_pct=25,
            constraints=("capacity 120", "two-item menu"),
            seed=4,
        ),
        CounterpartyProfile(
            "sponsor_noncommittal",
            "Noncommittal Sponsor",
            kind="cafe",
            persona="noncommittal_sponsor",
            open_inr=12000,
            floor_inr=5000,
            ceiling_inr=18000,
            deliverables=("logo visibility", "social mentions"),
            requires_internal_approval=True,
            seed=5,
        ),
    ]
    return {profile.counterparty_id: profile for profile in rows}
