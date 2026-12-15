"""The Operator Agent: turn an organiser's instruction into bounded, inspectable work.

V2 adds an operator above the existing supervisor. The operator reads one instruction,
resolves it against the event's persistent context, and calls deterministic tools. It is
not a free-running agent: every tool name is on a fixed list, every money amount is checked
by `objective.py`, and nothing that commits money or books a meeting happens until a human
approves it.

Offline behaviour is rule-based and reproducible. A Groq client may be passed to interpret
the instruction, but the model only chooses an intent and extracts values; it never confirms
an offer, changes a balance, or invents a tool. If the model's answer is invalid, the rules
take over.

Everything here is simulated. Contacts are directory entries, messages are drafts, meetings
are proposals, and the activity feed is a record of what the code did, not private reasoning.
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src import llm
from src.cafes import load_cafes
from src.counterparty import (
    CounterpartyProfile,
    CounterpartyState,
    ScriptedCounterparty,
    profile_from_cafe,
    profile_from_vendor,
)
from src.discovery import rank_cafes
from src.objective import (
    ObjectiveError,
    SponsorshipPlan,
    SponsorshipObjective,
    plan_from_event,
)
from src.personas import personas_for
from src.pitch import template as pitch_template
from src.revisions import PlanReview, PlanVersion, RevisionError, RevisionRequest

try:  # the log is an optional observer; importing it must never break the operator
    from src.observability import RunLog
except Exception:  # pragma: no cover - only if a partial install ships
    RunLog = None  # type: ignore[assignment]

CURRENCY = "INR"
MODE = "simulation"

INTENT_NAMES = (
    "set_objective",
    "update_objective",
    "discover_cafes",
    "discover_vendors",
    "contact_cafe",
    "contact_vendor",
    "send_message",
    "check_replies",
    "get_conversation",
    "schedule_meeting",
    "allocate_sponsor",
    "request_changes",
    "reject",
    "approve",
    "get_status",
    "list_contacts",
    "cancel",
    "retry_last",
    "help",
    "clarify",
)
TRACKS = ("catering", "sponsorship", "all")
CONTACT_STATUSES = frozenset(
    {
        "discovered",
        "contacted",
        "interested",
        "tentative",
        "reserved",
        "confirmed",
        "declined",
        "withdrawn",
        "meeting_requested",
        "meeting_scheduled",
    }
)
CONTEXT_STATUSES = frozenset(
    {
        "intake",
        "sourcing",
        "awaiting_approval",
        "approved",
        "revision_requested",
        "cancelled",
    }
)


class OperatorError(ValueError):
    """Raised when an instruction cannot be carried out as written."""


class ClarificationNeeded(OperatorError):
    """The operator has to ask a question before it can change anything."""


def _text(value, label: str) -> str:
    value = str(value or "").strip()
    if not value:
        raise OperatorError(f"{label} cannot be empty")
    return value


def _money(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise OperatorError(f"{label} must be a whole number of rupees, zero or more")
    return value


def _count(value, label: str, minimum: int = 1, maximum: int = 50) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise OperatorError(f"{label} must be a whole number")
    return max(minimum, min(maximum, value))


def _inr(amount) -> str:
    if amount is None:
        return "-"
    return f"Rs {int(amount):,}"


@dataclass
class Contact:
    """One vendor or cafe the organiser is talking to. Messages are drafts, not sent."""

    contact_id: str
    name: str
    kind: str = "cafe"
    status: str = "discovered"
    fit_score: int = 0
    area: str = ""
    reason: str = ""
    messages: list[dict] = field(default_factory=list)
    offer_inr: int | None = None
    slot_id: str | None = None
    next_action: str = ""
    meeting: dict | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.contact_id = _text(self.contact_id, "contact_id")
        self.name = _text(self.name, "contact name")
        if self.kind not in {"cafe", "vendor"}:
            raise OperatorError(f"unknown contact kind {self.kind!r}")
        if self.status not in CONTACT_STATUSES:
            raise OperatorError(f"unknown contact status {self.status!r}")
        if self.offer_inr is not None:
            self.offer_inr = _money(self.offer_inr, "contact offer")
        self.messages = [dict(message) for message in self.messages]
        self.meta = dict(self.meta)

    def add_message(self, role: str, body: str, *, day: int = 0, subject: str = "") -> dict:
        if role not in {"agent", "contact", "operator"}:
            raise OperatorError(f"unknown message role {role!r}")
        message = {
            "day": day,
            "role": role,
            "subject": subject,
            "body": _text(body, "message body"),
            "simulated": True,
        }
        self.messages.append(message)
        return message

    def summary(self) -> dict:
        return {
            "contact_id": self.contact_id,
            "name": self.name,
            "kind": self.kind,
            "status": self.status,
            "fit_score": self.fit_score,
            "offer_inr": self.offer_inr,
            "slot_id": self.slot_id,
            "next_action": self.next_action,
            "messages": len(self.messages),
            "meeting": copy.deepcopy(self.meeting),
        }


@dataclass
class Approval:
    """One human decision. `payload` names exactly what will change if approved."""

    approval_id: str
    kind: str
    summary: str
    payload: dict = field(default_factory=dict)
    options: tuple[str, ...] = ("approve", "reject")
    status: str = "pending"

    def __post_init__(self):
        self.approval_id = _text(self.approval_id, "approval_id")
        self.kind = _text(self.kind, "approval kind")
        self.summary = _text(self.summary, "approval summary")
        self.payload = copy.deepcopy(dict(self.payload))
        self.options = tuple(self.options)
        if self.status not in {"pending", "approved", "rejected", "cancelled"}:
            raise OperatorError(f"unknown approval status {self.status!r}")

    def summary_row(self) -> dict:
        return {
            "approval_id": self.approval_id,
            "kind": self.kind,
            "summary": self.summary,
            "options": list(self.options),
            "status": self.status,
            "simulated": True,
        }


@dataclass
class Intent:
    """One parsed action. The model may propose these; the code executes only known names."""

    name: str
    params: dict = field(default_factory=dict)
    source: str = "rules"
    confidence: float = 1.0

    def __post_init__(self):
        if self.name not in INTENT_NAMES:
            raise OperatorError(f"unknown intent {self.name!r}")
        self.params = copy.deepcopy(dict(self.params))
        if self.source not in {"rules", "llm"}:
            raise OperatorError(f"unknown intent source {self.source!r}")

    def summary_row(self) -> dict:
        return {"name": self.name, "params": copy.deepcopy(self.params), "source": self.source}


@dataclass
class OperatorReply:
    message: str
    intents: list[Intent]
    tool_calls: list[dict]
    activity: list[dict]
    pending: dict | None
    status: str
    summary: dict

    def __post_init__(self):
        self.message = str(self.message or "")
        self.pending = copy.deepcopy(self.pending)
        self.summary = copy.deepcopy(self.summary)


# --------------------------------------------------------------------------- context

@dataclass
class EventContext:
    """Everything a follow-up instruction needs, serialisable between sessions."""

    event: dict
    plan: SponsorshipPlan
    contacts: dict[str, Contact] = field(default_factory=dict)
    discoveries: list[dict] = field(default_factory=list)
    activity: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    conversation: list[dict] = field(default_factory=list)
    counterparty_states: dict[str, dict] = field(default_factory=dict)
    pending: Approval | None = None
    review: PlanReview | None = None
    day: int = 0
    status: str = "intake"
    mode: str = MODE

    def __post_init__(self):
        self.event = copy.deepcopy(dict(self.event))
        self.contacts = {key: value for key, value in dict(self.contacts).items()}
        self.discoveries = [copy.deepcopy(row) for row in self.discoveries]
        self.activity = [copy.deepcopy(row) for row in self.activity]
        self.tool_calls = [copy.deepcopy(row) for row in self.tool_calls]
        self.conversation = [copy.deepcopy(row) for row in self.conversation]
        self.counterparty_states = copy.deepcopy(dict(self.counterparty_states))
        if self.status not in CONTEXT_STATUSES:
            raise OperatorError(f"unknown context status {self.status!r}")
        if self.mode != MODE:
            raise OperatorError("this operator only runs in simulation mode")
        if self.review is not None:
            # The review and the context share one plan object after a load.
            self.review.sponsorship_plan = self.plan

    @classmethod
    def from_event(
        cls,
        event: dict,
        *,
        plan: SponsorshipPlan | None = None,
        contacts: dict[str, Contact] | None = None,
        review: PlanReview | None = None,
    ) -> "EventContext":
        return cls(
            event=copy.deepcopy(dict(event)),
            plan=plan or plan_from_event(event),
            contacts=contacts or {},
            review=review,
        )

    # ---- activity ----------------------------------------------------------------

    def record(
        self,
        action: str,
        *,
        tool: str = "",
        detail: dict | None = None,
        result: dict | None = None,
        state: str | None = None,
        ok: bool = True,
    ) -> dict:
        entry = {
            "seq": len(self.activity) + 1,
            "day": self.day,
            "action": action,
            "tool": tool,
            "detail": copy.deepcopy(detail or {}),
            "result": copy.deepcopy(result or {}),
            "state": state or self.status,
            "ok": ok,
            "simulated": True,
        }
        self.activity.append(entry)
        return entry

    def say(self, role: str, text: str, *, intents=()) -> dict:
        message = {
            "day": self.day,
            "role": role,
            "text": str(text or ""),
            "intents": [intent.summary_row() for intent in intents],
        }
        self.conversation.append(message)
        return message

    # ---- persistence -------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "mode": self.mode,
            "event": copy.deepcopy(self.event),
            "plan": _plan_to_dict(self.plan),
            "contacts": {key: asdict(value) for key, value in self.contacts.items()},
            "discoveries": copy.deepcopy(self.discoveries),
            "activity": copy.deepcopy(self.activity),
            "tool_calls": copy.deepcopy(self.tool_calls),
            "conversation": copy.deepcopy(self.conversation),
            "counterparty_states": copy.deepcopy(self.counterparty_states),
            "pending": asdict(self.pending) if self.pending else None,
            "review": _review_to_dict(self.review) if self.review else None,
            "day": self.day,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EventContext":
        if not isinstance(data, dict):
            raise OperatorError("an event context must be a mapping")
        plan = _plan_from_dict(data["plan"])
        contacts = {
            key: Contact(**value) for key, value in dict(data.get("contacts", {})).items()
        }
        pending = Approval(**data["pending"]) if data.get("pending") else None
        review = _review_from_dict(data["review"]) if data.get("review") else None
        context = cls(
            event=data["event"],
            plan=plan,
            contacts=contacts,
            discoveries=data.get("discoveries", []),
            activity=data.get("activity", []),
            tool_calls=data.get("tool_calls", []),
            conversation=data.get("conversation", []),
            counterparty_states=data.get("counterparty_states", {}),
            pending=pending,
            review=review,
            day=int(data.get("day", 0)),
            status=data.get("status", "intake"),
            mode=data.get("mode", MODE),
        )
        if review is not None:
            review.sponsorship_plan = context.plan
        return context

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "EventContext":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ---- reporting ---------------------------------------------------------------

    def status_summary(self) -> dict:
        plan_summary = asdict(self.plan.summary())
        counts: dict[str, int] = {}
        for contact in self.contacts.values():
            counts[contact.status] = counts.get(contact.status, 0) + 1
        return {
            "event": self.event.get("name", "event"),
            "day": self.day,
            "status": self.status,
            "objective": plan_summary,
            "contacts": counts,
            "pending": self.pending.summary_row() if self.pending else None,
            "versions": self.review.change_log() if self.review else [],
            "activity": [entry["action"] for entry in self.activity[-5:]],
            "simulated": True,
        }

    def status_text(self) -> str:
        summary = self.plan.summary()
        lines = [
            f"{self.event.get('name', 'Event')}: {_inr(summary.target_inr)} target "
            f"across {summary.required_stalls} stall(s).",
            f"Confirmed {_inr(summary.confirmed_inr)}; tentative {_inr(summary.tentative_inr)}; "
            f"approved {_inr(summary.approved_inr)}; shortfall {_inr(summary.shortfall_inr)}.",
            f"Slots: {summary.slots_filled} filled, {summary.slots_reserved} reserved, "
            f"{summary.slots_open} open.",
        ]
        if self.contacts:
            counts: dict[str, int] = {}
            for contact in self.contacts.values():
                counts[contact.status] = counts.get(contact.status, 0) + 1
            detail = ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
            lines.append(f"Contacts: {len(self.contacts)} ({detail}).")
        if self.pending:
            lines.append(f"Pending: {self.pending.summary}")
        else:
            lines.append("Pending: nothing awaiting approval.")
        if summary.next_action:
            lines.append(f"Next: {_next_action_text(summary.next_action)}.")
        if self.review:
            lines.append(
                f"Plan: version {self.review.current.version}, {self.review.status}."
            )
        return "\n".join(lines)

# --------------------------------------------------------------------------- serialise

def _plan_to_dict(plan: SponsorshipPlan) -> dict:
    return {
        "objective": asdict(plan.objective),
        "sponsors": {key: asdict(value) for key, value in plan.sponsors.items()},
        "slots": [asdict(slot) for slot in plan.slots],
        "offers": [asdict(offer) for offer in plan.offers],
        "allocations": [asdict(allocation) for allocation in plan.allocations],
        "history": copy.deepcopy(plan.history),
    }


def _plan_from_dict(data: dict) -> SponsorshipPlan:
    return SponsorshipPlan(
        objective=SponsorshipObjective(**data["objective"]),
        sponsors={
            key: _sponsor_from_dict(value)
            for key, value in dict(data.get("sponsors", {})).items()
        },
        slots=[_slot_from_dict(value) for value in data.get("slots", [])],
        offers=[_offer_from_dict(value) for value in data.get("offers", [])],
        allocations=[_allocation_from_dict(value) for value in data.get("allocations", [])],
        history=copy.deepcopy(data.get("history", [])),
    )


def _sponsor_from_dict(data: dict):
    from src.objective import Sponsor

    return Sponsor(**data)


def _slot_from_dict(data: dict):
    from src.objective import StallSlot

    return StallSlot(**data)


def _offer_from_dict(data: dict):
    from src.objective import SponsorOffer

    return SponsorOffer(**data)


def _allocation_from_dict(data: dict):
    from src.objective import Allocation

    return Allocation(**data)


def _review_to_dict(review: PlanReview) -> dict:
    return {
        "event": copy.deepcopy(review.event),
        "catering": copy.deepcopy(review.catering),
        "sponsorship": copy.deepcopy(review.sponsorship),
        "catering_pool": copy.deepcopy(review.catering_pool),
        "sponsorship_plan": _plan_to_dict(review.sponsorship_plan)
        if review.sponsorship_plan
        else None,
        "day": review.day,
        "versions": [
            {
                "version": version.version,
                "status": version.status,
                "catering": copy.deepcopy(list(version.catering)),
                "sponsorship": copy.deepcopy(list(version.sponsorship)),
                "changes": list(version.changes),
                "reason": version.reason,
                "objective_summary": copy.deepcopy(version.objective_summary),
                "supersedes": version.supersedes,
                "created_day": version.created_day,
                "approved": version.approved,
                "committed": version.committed,
            }
            for version in review.versions
        ],
        "request": asdict(review.request) if review.request else None,
        "status": review.status,
        "history": copy.deepcopy(review.history),
    }


def _review_from_dict(data: dict) -> PlanReview:
    versions = [
        PlanVersion(
            version=value["version"],
            status=value["status"],
            catering=tuple(value.get("catering", ())),
            sponsorship=tuple(value.get("sponsorship", ())),
            changes=tuple(value.get("changes", ())),
            reason=value.get("reason", ""),
            objective_summary=copy.deepcopy(value.get("objective_summary")),
            supersedes=value.get("supersedes"),
            created_day=value.get("created_day", 0),
            approved=value.get("approved", False),
            committed=value.get("committed", False),
        )
        for value in data.get("versions", [])
    ]
    request = None
    if data.get("request"):
        request = RevisionRequest(**data["request"])
    return PlanReview(
        event=data["event"],
        catering=data.get("catering", []),
        sponsorship=data.get("sponsorship", []),
        catering_pool=data.get("catering_pool"),
        sponsorship_plan=_plan_from_dict(data["sponsorship_plan"])
        if data.get("sponsorship_plan")
        else None,
        day=int(data.get("day", 0)),
        versions=versions,
        request=request,
        status=data.get("status", "draft"),
        history=data.get("history", []),
    )


# --------------------------------------------------------------------------- parser

WORD_NUMBERS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def normalise(instruction: str) -> str:
    text = str(instruction or "").lower()
    text = text.replace("₹", " rs ").replace("inr", " rs ")
    text = text.replace(",", "")
    return re.sub(r"\s+", " ", text).strip()


def extract_amount(text: str) -> int | None:
    """The money in the sentence, never the stall count or a percentage."""
    amounts = []
    pattern = re.compile(r"(?:(rs|rupees)\s*)?(\d[\d]*)\s*(k|thousand)?\b")
    for match in pattern.finditer(text):
        prefix, raw, suffix = match.groups()
        value = int(raw)
        if suffix:
            value *= 1000
        rest = text[match.end(): match.end() + 14]
        if not prefix and re.match(r"\s*(stalls?|slots?|people|students|days?|%|percent)", rest):
            continue
        if value >= 1:
            amounts.append((value, bool(prefix)))
    currency = [value for value, marked in amounts if marked]
    if currency:
        return max(currency)
    large = [value for value, _ in amounts if value >= 1000]
    return max(large) if large else None


def extract_stalls(text: str) -> int | None:
    match = re.search(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s*"
        r"(?:sponsorship\s+)?(?:stalls?|slots?)\b",
        text,
    )
    if not match:
        return None
    raw = match.group(1)
    value = int(raw) if raw.isdigit() else WORD_NUMBERS[raw]
    return value if value >= 1 else None


def extract_limit(text: str) -> int | None:
    match = re.search(
        r"(?:at least|show me|show|top|first|find|discover|shortlist)?\s*"
        r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"(?:candidates?|cafes?|sponsors?|vendors?|contacts?)",
        text,
    )
    if not match:
        return None
    raw = match.group(1)
    value = int(raw) if raw.isdigit() else WORD_NUMBERS[raw]
    return max(1, min(50, value))


def extract_advance(text: str) -> int | None:
    match = re.search(r"(\d+)\s*%\s*(?:advance|deposit)", text)
    if not match:
        match = re.search(r"(?:advance|deposit)\s*(?:limit\s*)?(?:to\s*)?(\d+)\s*%", text)
    if not match:
        return None
    value = int(match.group(1))
    return value if 0 <= value <= 100 else None


def extract_days(text: str) -> int:
    match = re.search(r"(\d+)\s*days?\b", text)
    if match:
        return max(0, min(30, int(match.group(1))))
    if any(
        phrase in text
        for phrase in ("next day", "advance a day", "advance the day", "wait a day", "tomorrow")
    ):
        return 1
    return 0


def find_track(text: str) -> str:
    catering = any(
        word in text
        for word in (
            "catering",
            "caterer",
            "vendor",
            "food",
            "menu",
            "dinner",
            "lunch",
            "meal",
            "cater",
        )
    )
    sponsorship = any(
        word in text for word in ("sponsor", "cafe", "stall", "slot", "brand")
    )
    if catering and sponsorship:
        return "all"
    if catering:
        return "catering"
    return "sponsorship"


def find_slot(text: str) -> str | None:
    if "premium" in text:
        return "slot_1"
    match = re.search(r"slot[_\s-]?(\d+)", text)
    return f"slot_{int(match.group(1))}" if match else None


def _id_candidates(text: str) -> list[str]:
    names = []
    for raw in re.findall(r"\b(cafe|cat|vendor|brand)[_\s-]?(\d+)\b", text):
        prefix, number = raw
        prefix = {"vendor": "cat", "brand": "cafe"}.get(prefix, prefix)
        names.append(f"{prefix}_{int(number):02d}")
    return names


def find_contact_ref(text: str, context: EventContext) -> str | None:
    for candidate in _id_candidates(text):
        if candidate in context.contacts:
            return candidate
    for contact in context.contacts.values():
        name = contact.name.lower()
        if name in text or name.removeprefix("the ") in text:
            return contact.contact_id
    return None


def has_discovery_verb(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:find|discover|source|shortlist|look\s+for|search|show|"
            r"suggest|options|candidates|backup)\b",
            text,
        )
    )


def has_contact_verb(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:contact|message|email|reach\s+out(?:\s+to)?|"
            r"start\s+(?:a\s+)?conversations?|write\s+to|tell|ask|reply\s+to)\b",
            text,
        )
    )


def has_catering_need(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:catering|caterer|caterers|vendor|vendors|food|menu|dinner|"
            r"lunch|meal|cater)\b",
            text,
        )
    )


def discovery_kinds(text: str, track: str) -> list[str]:
    """Which directories one instruction should look in, in a sensible order."""
    kinds: list[str] = []
    if track in {"sponsorship", "all"} or re.search(
        r"\b(?:cafe|cafes|sponsor|sponsors|brand|brands|stall|stalls|slot|slots)\b",
        text,
    ):
        kinds.append("cafe")
    if has_catering_need(text):
        kinds.append("vendor")
    if not kinds:
        kinds.append("vendor" if track == "catering" else "cafe")
    return kinds


def _contact_command_target(text: str) -> str | None:
    match = re.search(
        r"\b(?:contact|message|email|reach\s+out\s+to|write\s+to|"
        r"send\s+(?:a\s+message\s+)?to|"
        r"start\s+(?:a\s+)?conversations?\s+with|tell|ask)\s+(.+)$",
        text,
    )
    return match.group(1).strip(" .!?") if match else None


def collective_contact_target(
    text: str,
    context: EventContext,
    track: str,
) -> tuple[str, int] | None:
    """Resolve 'these cafes', 'the caterers' or 'all of them' to a contact kind.

    Returns (kind, count), where kind is cafe, vendor or all. A specific contact name
    never lands here: unresolved named text falls through so the tool can ask.
    """
    target = _contact_command_target(text) or ""
    lowered = target.lower()

    if re.match(r"^(?:all\s+(?:of\s+)?)?(?:them|everyone|both)\b", lowered):
        if re.search(r"\b(?:cafes?|sponsors?|brands?)\b", text) and not has_catering_need(text):
            return "cafe", 20
        if has_catering_need(text):
            return "vendor", 20
        known_kinds = {contact.kind for contact in context.contacts.values()}
        if track == "all" or known_kinds == {"cafe", "vendor"}:
            return "all", 20
        if known_kinds == {"vendor"}:
            return "vendor", 20
        return "cafe", 20

    generic = re.match(
        r"^(?:(?:all|every|both|these|those|the)\s+)*"
        r"(?:best|top|first|next|available|discovered|remaining)?\s*"
        r"(cafes?|sponsors?|brands?|vendors?|caterers?|catering\s+vendors?|candidates?)\b",
        lowered,
    )
    if generic:
        word = generic.group(1)
        plural = word.endswith("s") or bool(
            re.search(r"\b(?:all|every|both|these|those)\b", lowered)
        )
        count = 20 if plural else 1
        mentions_cafes = bool(
            re.search(r"\b(?:cafes?|sponsors?|brands?)\b", lowered)
        )
        mentions_vendors = bool(
            re.search(r"\b(?:vendors?|caterers?|catering)\b", lowered)
        )
        if mentions_cafes and mentions_vendors:
            return "all", 20
        if word.startswith(("vendor", "caterer", "catering")):
            return "vendor", count
        if word.startswith("candidate"):
            return ("all", 20) if track == "all" else (
                ("vendor", 20) if track == "catering" else ("cafe", 20)
            )
        return "cafe", count

    return None


def _discovery_intents(kinds: list[str], limit: int | None = None) -> list[Intent]:
    intents: list[Intent] = []
    for kind in kinds:
        if kind == "vendor":
            intents.append(Intent("discover_vendors", {"limit": limit or 3}))
        else:
            intents.append(Intent("discover_cafes", {"limit": limit or 5}))
    return intents


def _contact_intents(
    context: EventContext,
    kind: str,
    contact_id: str | None,
    count: int,
) -> list[Intent]:
    """Turn a resolved target into one or more first-class outreach intents."""
    if contact_id:
        contact = context.contacts.get(contact_id)
        if contact is not None:
            tool = "contact_vendor" if contact.kind == "vendor" else "contact_cafe"
        else:
            # Unknown named targets default to the cafe tool, which asks for a known name.
            tool = "contact_cafe"
        return [Intent(tool, {"contact_id": contact_id, "count": 1})]

    if kind == "all":
        available = [
            candidate
            for candidate in ("cafe", "vendor")
            if any(contact.kind == candidate for contact in context.contacts.values())
        ]
        if not available:
            available = ["cafe"]
    else:
        available = [kind]
    return [
        Intent(
            "contact_vendor" if candidate == "vendor" else "contact_cafe",
            {"contact_id": None, "count": count},
        )
        for candidate in available
    ]


def find_offer_ref(text: str, context: EventContext) -> str | None:
    match = re.search(r"\bo(?:ffer)?[_\s-]?(\d+)\b", text)
    if match:
        number = match.group(1)
        for offer in context.plan.offers:
            if offer.offer_id.lower() in {f"o{number}", f"offer{number}", f"offer_{number}"}:
                return offer.offer_id
    contact_id = find_contact_ref(text, context)
    if contact_id:
        for offer in context.plan.offers:
            if offer.sponsor_id == contact_id:
                return offer.offer_id
    return None


def first_sentence(instruction: str) -> str:
    cleaned = re.split(r"(?<=[.!?;])\s+", str(instruction or "").strip(), maxsplit=1)
    return (cleaned[0] if cleaned else "").strip() or "operator requested changes"


def _reason_from(instruction: str) -> str:
    text = str(instruction or "").strip()
    lowered = text.lower()
    for prefix in ("please ", "reject the plan ", "revise the plan ", "reject ", "revise "):
        if lowered.startswith(prefix):
            text = text[len(prefix):].strip()
            lowered = text.lower()
    if lowered.startswith("because "):
        text = text[len("because "):].strip()
    return text or "operator requested changes"


def _message_body(instruction: str, contact_name: str = "") -> str:
    """Strip 'tell <contact> that' so the stored message reads like a sentence."""
    text = str(instruction or "").strip()
    name = re.escape(contact_name) if contact_name else r"[a-z0-9&' .-]{2,40}"
    match = re.match(
        rf"^(?:please\s+)?"
        rf"(?:tell|ask|message|reply\s+to|answer|write\s+to|"
        rf"send\s+(?:a\s+message\s+)?to)\s+{name}\s*"
        rf"(?:that|:|-)?\s*(.*)$",
        text,
        re.IGNORECASE,
    )
    if match and match.group(1).strip():
        return match.group(1).strip()
    return text


def _is_approval(text: str) -> bool:
    # "three approved sponsors" is a condition, not an instruction to approve a plan.
    if re.search(r"\b(?:once|after|when|whenever|until|before|if)\b", text):
        return False
    positive = bool(re.search(r"\bapprove\b", text)) or any(
        phrase in text
        for phrase in (
            "go ahead",
            "accept the plan",
            "confirm the plan",
            "looks good",
            "proceed",
        )
    )
    negative = any(
        phrase in text
        for phrase in (
            "don't approve",
            "do not approve",
            "not approve",
            "without my approval",
            "don't confirm",
            "do not confirm",
        )
    )
    return positive and not negative


def _is_rejection(text: str) -> bool:
    return any(
        phrase in text
        for phrase in ("reject", "don't approve", "do not approve", "decline the plan")
    )


def rules_interpret(instruction: str, context: EventContext) -> list[Intent]:
    """Deterministic interpretation: same sentence, same intents, no model call."""
    text = normalise(instruction)
    if not text:
        return [Intent("clarify", {"question": "What would you like me to do?"})]

    amount = extract_amount(text)
    stalls = extract_stalls(text)
    limit = extract_limit(text)
    track = find_track(text)
    contact_id = find_contact_ref(text, context)
    raw_ids = _id_candidates(text)
    if contact_id is None and raw_ids:
        contact_id = raw_ids[0]
    offer_id = find_offer_ref(text, context)

    if any(phrase in text for phrase in ("what can you do", "help me", "capabilities")):
        return [Intent("help")]

    if re.match(
        r"^(?:please\s+)?(?:retry|try again|run that again|retry that|retry the last)",
        text,
    ):
        return [Intent("retry_last")]

    if _is_approval(text):
        return [Intent("approve")]
    if _is_rejection(text):
        return [Intent("reject", {"reason": _reason_from(instruction)})]

    wants_replies = any(
        phrase in text
        for phrase in (
            "check replies",
            "any replies",
            "who replied",
            "hear back",
            "check messages",
            "check the inbox",
            "advance a day",
            "advance the day",
            "next day",
            "wait for replies",
            "process replies",
            "run the mailbox",
        )
    )
    if wants_replies:
        return [
            Intent(
                "check_replies",
                {"contact_id": contact_id, "days": extract_days(text)},
            )
        ]

    # An instruction can describe a limit without asking us to change the objective.
    if re.search(r"\b(?:don'?t|do\s+not|never)\s+(?:accept|settle\s+for|go\s+below)\b", text):
        return [
            Intent(
                "clarify",
                {
                    "question": (
                        "Understood. I will treat that as a floor, not as the total target, "
                        "and I have not changed the objective. Tell me the total target and "
                        "stall count separately if you want me to update it."
                    )
                },
            )
        ]

    no_outreach = any(
        phrase in text
        for phrase in (
            "before contacting anyone",
            "before contacting anybody",
            "before you contact",
            "without contacting",
            "don't contact",
            "do not contact",
            "not contact anyone",
            "no one yet",
            "options first",
        )
    )
    wants_send = bool(
        re.match(
            r"^(?:please\s+)?(?:tell|ask|message|reply\s+to|answer|write\s+to)\s+",
            text,
        )
        or re.match(r"^(?:please\s+)?send\s+(?:a\s+message\s+)?to\s+", text)
    )
    wants_discover = has_discovery_verb(text) or any(
        phrase in text
        for phrase in (
            "more sponsors",
            "local brands",
            "backup",
        )
    )
    wants_contact = has_contact_verb(text) or any(
        phrase in text
        for phrase in (
            "start three",
            "send a message",
            "reach out",
        )
    )
    if no_outreach:
        wants_contact = False

    collective = collective_contact_target(text, context, track)
    if collective:
        contact_id = None

    if wants_send:
        body = _message_body(instruction, "")
        if collective:
            kind, count = collective
            target_text = _contact_command_target(text) or ""
            body_match = re.search(r"\bthat\s+(.+)$", text)
            body = body_match.group(1).strip() if body_match else ""
            if not body:
                pronoun_tail = re.match(
                    r"^(?:please\s+)?(?:tell|ask|message|email|reply\s+to|"
                    r"answer|write\s+to|send\s+(?:a\s+message\s+)?to)\s+"
                    r"(?:all\s+(?:of\s+)?)?(?:them|everyone|both)\s+(.+)$",
                    str(instruction).strip(),
                    re.IGNORECASE,
                )
                if pronoun_tail:
                    body = pronoun_tail.group(1).strip()
            if not body:
                generic_tail = re.match(
                    r"^(?:(?:all|every|both|these|those|the)\s+)*"
                    r"(?:best|top|first|next|available|discovered|remaining)?\s*"
                    r"(?:cafes?|sponsors?|brands?|vendors?|caterers?|"
                    r"catering\s+vendors?|candidates?)\b\s*(.+)$",
                    target_text,
                )
                if generic_tail:
                    body = generic_tail.group(1).strip()
            if body:
                intents = []
                if wants_discover:
                    for discovery in discovery_kinds(text, track):
                        if discovery == "cafe":
                            intents.append(Intent("discover_cafes", {"limit": limit or 5}))
                        else:
                            intents.append(Intent("discover_vendors", {"limit": limit or 3}))
                for target_kind in (("cafe", "vendor") if kind == "all" else (kind,)):
                    intents.append(
                        Intent(
                            "send_message",
                            {
                                "contact_id": None,
                                "kind": target_kind,
                                "count": count,
                                "body": body,
                            },
                        )
                    )
                return intents
            intents = []
            if wants_discover:
                for discovery in discovery_kinds(text, track):
                    if discovery == "cafe":
                        intents.append(Intent("discover_cafes", {"limit": limit or 5}))
                    else:
                        intents.append(Intent("discover_vendors", {"limit": limit or 3}))
            intents.extend(_contact_intents(context, kind, None, count))
            return intents

        contact = context.contacts.get(contact_id) if contact_id else None
        params = {
            "contact_id": contact_id,
            "body": _message_body(instruction, contact.name if contact else ""),
        }
        if contact_id is None:
            # The instruction names someone we do not know. Pass the name through so the
            # handler can say so instead of silently using the only contact.
            match = re.match(
                r"^(?:please\s+)?(?:tell|ask|message|reply\s+to|answer|write\s+to|"
                r"send\s+(?:a\s+message\s+)?to)\s+(.+)$",
                text,
            )
            if match:
                rest = match.group(1).strip()
                first, _, remainder = rest.partition(" ")
                if first in {"them", "him", "her"}:
                    params["contact_id"] = None
                    if remainder.strip():
                        params["body"] = remainder.strip()
                elif first not in {
                    "the",
                    "all",
                    "these",
                    "those",
                    "my",
                    "every",
                    "both",
                    "top",
                }:
                    target = re.split(r"\s+that\s+|:", rest, maxsplit=1)[0].strip()
                    if target and target not in {"the contact"}:
                        params["contact_id"] = target
                        params["body"] = ""
        return [Intent("send_message", params)]

    if wants_contact and contact_id is None:
        named = re.search(
            r"(?:contact|reach out to|message|email)\s+([a-z][a-z&' -]{1,40})",
            text,
        )
        if named:
            candidate = named.group(1).strip()
            first = candidate.split()[0]
            if first not in {
                "them",
                "him",
                "her",
                "the",
                "a",
                "all",
                "top",
                "more",
                "candidate",
                "candidates",
                "everyone",
                "these",
                "those",
                "any",
                "some",
            } and not collective:
                # Keep the raw name so the tool can ask rather than guessing a contact.
                contact_id = candidate
    wants_revision = any(
        phrase in text
        for phrase in (
            "request changes",
            "revise",
            "revision",
            "change the plan",
            "not happy",
            "too expensive",
            "another revision",
        )
    ) or ("find alternatives" in text and track != "sponsorship")
    if any(phrase in text for phrase in ("advance limit", "raise the advance", "increase the advance")):
        wants_revision = True

    if wants_revision:
        params = {"reason": _reason_from(instruction), "track": track}
        advance = extract_advance(text)
        if advance is not None:
            params["max_advance_pct"] = advance
        if "do not change" in text and "budget" in text:
            params["preserve_budget"] = True
        if contact_id:
            params["exclude_contact_ids"] = (contact_id,)
        objective_changes = {}
        if amount is not None and track in {"sponsorship", "all"}:
            objective_changes["target_inr"] = amount
        if stalls is not None and track in {"sponsorship", "all"}:
            objective_changes["required_stalls"] = stalls
        if objective_changes:
            params["objective_changes"] = objective_changes
        return [Intent("request_changes", params)]

    if any(phrase in text for phrase in ("meeting", "schedule a call", "schedule", "call with")):
        return [
            Intent(
                "schedule_meeting",
                {"contact_id": contact_id, "preferences": str(instruction).strip()},
            )
        ]

    if any(phrase in text for phrase in ("conversation", "thread", "messages with", "show chat")):
        return [Intent("get_conversation", {"contact_id": contact_id})]

    if any(phrase in text for phrase in ("allocate", "assign")) or (
        "give" in text and ("slot" in text or offer_id or "sponsor" in text)
    ):
        return [
            Intent(
                "allocate_sponsor",
                {"offer_id": offer_id or contact_id, "slot_id": find_slot(text)},
            )
        ]

    if any(
        phrase in text
        for phrase in (
            "status",
            "where are we",
            "how much",
            "summary",
            "progress",
            "pending",
            "update me",
            "what's the state",
        )
    ):
        return [Intent("get_status")]

    if any(phrase in text for phrase in ("contacts", "who did you contact", "conversations")) and not wants_discover:
        return [Intent("list_contacts")]

    if wants_contact:
        intents: list[Intent] = []
        if wants_discover:
            intents.extend(_discovery_intents(discovery_kinds(text, track), limit))
        if collective:
            kind, count = collective
            intents.extend(_contact_intents(context, kind, None, count))
        elif contact_id:
            intents.extend(_contact_intents(context, track, contact_id, 1))
        else:
            target_kind = "all" if track == "all" else (
                "vendor" if track == "catering" else "cafe"
            )
            intents.extend(_contact_intents(context, target_kind, None, 1))
        return intents

    objective_words = (
        "target",
        "sponsorship",
        "stall",
        "slot",
        "raise",
        "lower",
        "set",
        "change",
        "across",
        "through",
        "need",
        "want",
    )
    changes_objective = (amount is not None or stalls is not None) and any(
        word in text for word in objective_words
    )
    if changes_objective:
        params = {
            "amount_inr": amount,
            "stalls": stalls,
            "equal": any(word in text for word in ("equal", "evenly", "same amount")),
        }
        intents = [Intent("update_objective", params)]
        if wants_discover or has_catering_need(text):
            intents.extend(_discovery_intents(discovery_kinds(text, track), limit))
        if wants_contact:
            if collective:
                kind, count = collective
                intents.extend(_contact_intents(context, kind, None, count))
            elif contact_id:
                intents.extend(_contact_intents(context, track, contact_id, 1))
        return intents

    if has_catering_need(text) and not wants_discover and not wants_contact:
        # "We want dinner for 500" is a sourcing request even without the word "find".
        return _discovery_intents(["vendor"], limit)

    if wants_discover:
        return _discovery_intents(discovery_kinds(text, track), limit)

    if any(phrase in text for phrase in ("cancel", "stop the event", "abort")):
        return [Intent("cancel")]

    return [
        Intent(
            "clarify",
            {
                "question": (
                    "I can set a sponsorship target, find cafes or vendors, contact a "
                    "candidate, check replies, show status, request a revision or approve "
                    "a pending allocation. What would you like me to do?"
                )
            },
        )
    ]

# --------------------------------------------------------------------------- agent

class OperatorAgent:
    """One persistent operator over one event context."""

    def __init__(
        self,
        context: EventContext,
        *,
        cafes: list[dict] | None = None,
        vendors: list[dict] | None = None,
        client=None,
        counterparties: dict[str, CounterpartyProfile] | None = None,
        simulator=None,
        event_log=None,
    ):
        self.context = context
        self.cafes = copy.deepcopy(cafes) if cafes is not None else load_cafes()
        self.vendors = (
            copy.deepcopy(vendors)
            if vendors is not None
            else [asdict(persona) for persona in personas_for("catering")]
        )
        # A client is opt-in. Without it every instruction is interpreted by the rules.
        self.client = client
        # The scripted counterparty is the offline default. Pass a simulator explicitly
        # (for example RoutedCounterparty) to let a model play the rich personas.
        self.counterparties = dict(counterparties or {})
        self.simulator = simulator or ScriptedCounterparty()
        # UI-only event sink. It is set for the duration of one handle() call and is
        # deliberately not persisted with the event context.
        self._on_event = None
        # Optional append-only execution log. Also not persisted in the event context;
        # `activity` and `tool_calls` remain the durable business records.
        if event_log is None and RunLog is not None:
            event_log = RunLog()
        self.event_log = event_log

    # ---- public surface ----------------------------------------------------------

    def _emit(self, event: str, **payload) -> None:
        """Send one safe execution event to the optional UI listener."""
        row = {"event": event, "day": self.context.day, "simulated": True}
        row.update(copy.deepcopy(payload))
        if self.event_log is not None:
            self.event_log.append(row)
        if self._on_event is None:
            return
        self._on_event(row)

    def handle(
        self,
        instruction: str,
        *,
        day: int | None = None,
        on_event=None,
    ) -> OperatorReply:
        """Interpret and execute one operator instruction.

        `on_event` receives small, UI-safe dictionaries as each step runs. It is how
        the Streamlit workspace shows progress instead of waiting for the final reply.
        """
        instruction = str(instruction or "").strip()
        if day is not None:
            self.context.day = int(day)
        if on_event is not None:
            self._on_event = on_event
        try:
            self.context.say("user", instruction)
            self._emit("task_started", instruction=instruction, status=self.context.status)

            tool_start = len(self.context.tool_calls)
            activity_start = len(self.context.activity)
            from src.operator_graph import build_operator_graph

            graph = getattr(self, "_operator_graph", None)
            if graph is None:
                graph = build_operator_graph(self)
                self._operator_graph = graph
            result = graph.invoke({"instruction": instruction})
            intents = result.get("intents") or []
            message = result.get("message", "")
            self.context.say("assistant", message, intents=intents)
            self._emit(
                "task_completed",
                status=self.context.status,
                message=message,
                pending=self.context.pending.summary_row() if self.context.pending else None,
            )

            return OperatorReply(
                message=message,
                intents=intents,
                tool_calls=copy.deepcopy(self.context.tool_calls[tool_start:]),
                activity=copy.deepcopy(self.context.activity[activity_start:]),
                pending=self.context.pending.summary_row() if self.context.pending else None,
                status=self.context.status,
                summary=self.context.status_summary(),
            )
        finally:
            self._on_event = None

    def interpret(self, instruction: str) -> list[Intent]:
        """Use the deterministic planner first, then ask the model for genuinely new cases.

        The rules understand the app's compound instructions, collective references and
        safety constraints. A model is only consulted when the rules cannot classify the
        sentence at all, so a model can never turn "these cafes" into a fake contact id.
        """
        ruled = rules_interpret(instruction, self.context)
        if ruled and not (len(ruled) == 1 and ruled[0].name == "clarify"):
            return ruled
        if self.client is not None:
            intents = self._llm_interpret(instruction)
            if intents:
                return intents
        return ruled

    def execute(self, intent: Intent) -> str:
        handler = getattr(self, f"_tool_{intent.name}", None)
        self._emit(
            "tool_requested",
            tool=intent.name,
            source=intent.source,
            args=_safe_payload(intent.params),
        )
        if handler is None:
            message = f"I do not have a tool called {intent.name!r}."
            self._record_tool(intent, intent.params, {"error": message}, ok=False)
            self._emit("tool_failed", tool=intent.name, error=message)
            return message
        try:
            message, result = handler(**intent.params)
        except ClarificationNeeded as exc:
            self._record_tool(intent, intent.params, {"error": str(exc)}, ok=False)
            self._emit("tool_failed", tool=intent.name, error=str(exc))
            return str(exc)
        except (ObjectiveError, RevisionError, OperatorError, ValueError) as exc:
            message = f"I could not do that: {exc}"
            self._record_tool(intent, intent.params, {"error": str(exc)}, ok=False)
            self._emit("tool_failed", tool=intent.name, error=str(exc))
            return message
        self._record_tool(intent, intent.params, result)
        return message

    def _record_tool(self, intent: Intent, args: dict, result: dict, *, ok: bool = True) -> None:
        entry = {
            "day": self.context.day,
            "tool": intent.name,
            "args": copy.deepcopy(args),
            "ok": ok,
            "result": copy.deepcopy(result),
            "source": intent.source,
            "simulated": True,
        }
        self.context.tool_calls.append(entry)
        self.context.record(
            intent.name,
            tool=intent.name,
            detail=args,
            result=result,
            ok=ok,
        )
        self._emit(
            "tool_completed",
            tool=intent.name,
            ok=ok,
            result=_safe_payload(result),
        )

    # ---- objective ---------------------------------------------------------------

    def _tool_set_objective(self, **params):
        return self._apply_objective(**params)

    def _tool_update_objective(self, **params):
        return self._apply_objective(**params)

    def _apply_objective(
        self,
        amount_inr: int | None = None,
        stalls: int | None = None,
        equal: bool = False,
        **_,
    ):
        if amount_inr is None and stalls is None:
            raise ClarificationNeeded(
                "What total sponsorship target and how many stalls should I use?"
            )
        current = self.context.plan.objective
        before = {
            "target_inr": current.target_inr,
            "required_stalls": current.required_stalls,
            "allocation_mode": current.allocation_mode,
        }
        target = current.target_inr if amount_inr is None else _money(amount_inr, "target")
        count = current.required_stalls if stalls is None else int(stalls)
        count = _count(count, "stalls")

        changes: dict = {"target_inr": target, "required_stalls": count}
        if equal:
            if target % count:
                raise ClarificationNeeded(
                    f"{_inr(target)} does not divide evenly across {count} stalls. "
                    "I will keep flexible allocation unless you give a per-stall amount."
                )
            changes["allocation_mode"] = "equal"
            changes["per_stall_target_inr"] = target // count
        elif current.allocation_mode == "equal":
            if target % count:
                raise ClarificationNeeded(
                    "The current objective uses equal allocation, and the new target "
                    "does not divide evenly. Say 'flexible' to change the mode."
                )
            changes["per_stall_target_inr"] = target // count

        try:
            objective = self.context.plan.revise_objective(**changes)
        except ObjectiveError as exc:
            raise ClarificationNeeded(str(exc)) from exc

        self.context.event["sponsorship_target_inr"] = objective.target_inr
        self.context.event["sponsorship_required_stalls"] = objective.required_stalls
        self.context.event["sponsorship_allocation_mode"] = objective.allocation_mode
        if objective.per_stall_target_inr is not None:
            self.context.event["sponsorship_per_stall_inr"] = objective.per_stall_target_inr
        else:
            self.context.event.pop("sponsorship_per_stall_inr", None)
        self.context.status = "sourcing"

        summary = asdict(self.context.plan.summary())
        self._emit(
            "constraint_updated",
            before=before,
            after={
                "target_inr": objective.target_inr,
                "required_stalls": objective.required_stalls,
                "allocation_mode": objective.allocation_mode,
            },
        )
        if objective.allocation_mode == "equal":
            detail = f"equal allocation, {_inr(objective.per_stall_target_inr)} per stall"
        else:
            detail = "flexible allocation"
        message = (
            f"Sponsorship objective updated: {_inr(objective.target_inr)} total across "
            f"{objective.required_stalls} stall(s), {detail}. The total is one target, "
            "not that amount per stall."
        )
        return message, {"objective": summary}

    # ---- discovery ---------------------------------------------------------------

    def _tool_discover_cafes(self, limit: int = 5, **_):
        limit = _count(_as_int(limit, "limit"), "limit", 1, 20)
        if not self.cafes:
            raise ClarificationNeeded("The cafe directory is empty.")
        ranked = rank_cafes(self.context.event, self.cafes, limit=limit)
        candidates = []
        for cafe in ranked:
            contact = self.context.contacts.get(cafe["cafe_id"])
            if contact is None:
                contact = Contact(
                    contact_id=cafe["cafe_id"],
                    name=cafe["name"],
                    kind="cafe",
                    fit_score=int(cafe.get("score", 0)),
                    area=cafe.get("area", ""),
                    reason=_fit_reason(cafe),
                    meta=copy.deepcopy(cafe),
                )
                self.context.contacts[contact.contact_id] = contact
            else:
                contact.fit_score = int(cafe.get("score", contact.fit_score))
                contact.reason = _fit_reason(cafe)
                contact.meta = copy.deepcopy(cafe)
            row = {
                "contact_id": contact.contact_id,
                "name": contact.name,
                "fit_score": contact.fit_score,
                "reaches_target": bool(cafe.get("reaches_target")),
                "reason": contact.reason,
                "status": contact.status,
            }
            candidates.append(row)
            if all(
                item["contact_id"] != contact.contact_id
                for item in self.context.discoveries
            ):
                self.context.discoveries.append(copy.deepcopy(row))
        self.context.status = "sourcing"

        names = ", ".join(f"{row['name']} ({row['fit_score']})" for row in candidates)
        if self.context.plan.objective.target_inr == 0:
            note = "No target is set yet, so ranking only reflects fit."
        elif all(row["reaches_target"] for row in candidates):
            note = "Every candidate can reach the target on its own; nothing is committed."
        else:
            note = (
                "Some candidates are below the target on their own; they stay ranked "
                "because discovery is not a commitment."
            )
        message = (
            f"Shortlisted {len(candidates)} candidate(s): {names}. {note} "
            "No outreach has been sent. Ask me to contact a candidate, or name one."
        )
        return message, {"candidates": candidates, "limit": limit}

    def _tool_discover_vendors(self, limit: int = 3, **_):
        limit = _count(_as_int(limit, "limit"), "limit", 1, 10)
        candidates = []
        for persona in self.vendors[:limit]:
            vendor_id = persona.get("vendor_id")
            if not vendor_id:
                continue
            contact = self.context.contacts.get(vendor_id)
            if contact is None:
                contact = Contact(
                    contact_id=vendor_id,
                    name=persona.get("name", vendor_id),
                    kind="vendor",
                    fit_score=0,
                    reason=f"{persona.get('temperament', 'vendor')} vendor, directory price available",
                    meta=copy.deepcopy(persona),
                )
                self.context.contacts[vendor_id] = contact
            row = {
                "contact_id": vendor_id,
                "name": contact.name,
                "kind": "vendor",
                "temperament": persona.get("temperament", ""),
                "price_per_head": persona.get("price_per_head"),
                "status": contact.status,
            }
            candidates.append(row)
            if all(
                item["contact_id"] != contact.contact_id
                for item in self.context.discoveries
            ):
                self.context.discoveries.append(copy.deepcopy(row))
        if not candidates:
            raise ClarificationNeeded("No catering vendors are available in the directory.")
        self.context.status = "sourcing"
        message = (
            f"Found {len(candidates)} catering vendor(s) in the simulated directory: "
            + ", ".join(row["name"] for row in candidates)
            + ". These are candidates, not quotes."
        )
        return message, {"candidates": candidates}

    # ---- contacts ----------------------------------------------------------------

    def _tool_contact_cafe(self, contact_id: str | None = None, count: int = 1, **_) -> tuple[str, dict]:
        count = _count(_as_int(count, "count"), "count", 1, 20)
        targets = []
        if contact_id:
            targets = [self._resolve_contact(contact_id)]
        else:
            discovered = [
                contact
                for contact in self.context.contacts.values()
                if contact.kind == "cafe" and contact.status == "discovered"
            ]
            if not discovered:
                if any(contact.kind == "cafe" for contact in self.context.contacts.values()):
                    raise ClarificationNeeded(
                        "I have already contacted every discovered cafe. "
                        "Ask me to find more, or name a contact."
                    )
                raise ClarificationNeeded(
                    "No cafes have been discovered yet. Ask me to find cafes first."
                )
            discovered.sort(key=lambda item: (-item.fit_score, item.contact_id))
            targets = discovered[:count]

        contacted = []
        for contact in targets:
            if contact.kind != "cafe":
                raise ClarificationNeeded(f"{contact.name} is a vendor, not a cafe sponsor.")
            cafe = contact.meta or {"name": contact.name}
            draft = pitch_template(self.context.event, cafe)
            if contact.status == "discovered":
                subject = draft["subject"]
                body = draft["body"]
            else:
                subject = f"Following up with {contact.name}"
                body = (
                    f"Hello {contact.name},\n\nFollowing up on the sponsorship conversation "
                    f"for {self.context.event.get('name', 'the event')}. "
                    "Would you still like to discuss a stall?\n\nThank you"
                )
            contact.add_message(
                "agent",
                body,
                day=self.context.day,
                subject=subject,
            )
            self._emit(
                "message_sent",
                contact_id=contact.contact_id,
                name=contact.name,
                subject=subject,
                body=body,
            )
            if contact.status == "discovered":
                contact.status = "contacted"
            contact.next_action = "awaiting reply"
            contacted.append({"contact_id": contact.contact_id, "name": contact.name})
        self.context.status = "sourcing"
        names = ", ".join(item["name"] for item in contacted)
        message = (
            f"Prepared simulated outreach to {names}. The thread is stored locally; "
            "no message left this machine and no real cafe was contacted."
        )
        return message, {"contacted": contacted, "simulated": True}

    def _tool_contact_vendor(
        self, contact_id: str | None = None, count: int = 1, **_
    ) -> tuple[str, dict]:
        count = _count(_as_int(count, "count"), "count", 1, 20)
        if contact_id:
            targets = [self._resolve_contact(contact_id)]
        else:
            discovered = [
                contact
                for contact in self.context.contacts.values()
                if contact.kind == "vendor" and contact.status == "discovered"
            ]
            if not discovered:
                if any(contact.kind == "vendor" for contact in self.context.contacts.values()):
                    raise ClarificationNeeded(
                        "I have already contacted every discovered catering vendor. "
                        "Ask me to find more, or name one."
                    )
                raise ClarificationNeeded(
                    "No catering vendors have been discovered yet. Ask me to find caterers first."
                )
            discovered.sort(key=lambda item: item.contact_id)
            targets = discovered[:count]

        contacted = []
        event = self.context.event
        event_name = event.get("name", "the event")
        people = event.get("people", "the expected")
        date = event.get("date", "the event date")
        for contact in targets:
            if contact.kind != "vendor":
                raise ClarificationNeeded(f"{contact.name} is a cafe sponsor, not a caterer.")
            vendor = contact.meta or {"name": contact.name}
            price = vendor.get("price_per_head")
            price_line = (
                f"The directory lists about {_inr(price)} per head; please confirm."
                if price
                else "Please share your current per-head price."
            )
            if contact.status == "discovered":
                subject = f"Catering enquiry for {event_name}"
                body = (
                    f"Hello {contact.name},\n\n"
                    f"We are organising {event_name} for about {people} guests on {date}. "
                    "We would like a dinner quote, including a vegetarian option, service "
                    f"and any minimum headcount. {price_line}\n\n"
                    "Could you share availability and the advance you would need? "
                    "This is a simulated enquiry for a planning demo.\n\nThank you"
                )
            else:
                subject = f"Following up with {contact.name}"
                body = (
                    f"Hello {contact.name},\n\nFollowing up on catering for {event_name}. "
                    "Could you confirm availability and your current per-head price?\n\n"
                    "Thank you"
                )
            contact.add_message("agent", body, day=self.context.day, subject=subject)
            self._emit(
                "message_sent",
                contact_id=contact.contact_id,
                name=contact.name,
                subject=subject,
                body=body,
            )
            if contact.status == "discovered":
                contact.status = "contacted"
            contact.next_action = "awaiting quote"
            contacted.append({"contact_id": contact.contact_id, "name": contact.name})
        self.context.status = "sourcing"
        names = ", ".join(item["name"] for item in contacted)
        message = (
            f"Prepared simulated catering enquiries to {names}. The threads are stored "
            "locally; no message left this machine and no vendor was booked."
        )
        return message, {"contacted": contacted, "simulated": True}

    def _tool_get_conversation(self, contact_id: str | None = None, **_) -> tuple[str, dict]:
        contact = self._resolve_contact(contact_id)
        if not contact.messages:
            raise ClarificationNeeded(
                f"There is no conversation with {contact.name} yet. "
                "Ask me to contact them first."
            )
        lines = [f"Conversation with {contact.name} ({contact.kind}, simulated):"]
        for message in contact.messages:
            body = message.get("body", "")
            if len(body) > 320:
                body = body[:317] + "..."
            subject = f" [{message['subject']}]" if message.get("subject") else ""
            lines.append(f"- day {message.get('day', 0)} {message.get('role', '?')}{subject}: {body}")
        return "\n".join(lines), {
            "contact": contact.summary(),
            "messages": copy.deepcopy(contact.messages),
        }

    def _tool_send_message(
        self,
        contact_id: str | None = None,
        body: str | None = None,
        kind: str | None = None,
        count: int = 1,
        **_,
    ) -> tuple[str, dict]:
        text = str(body or "").strip()
        if contact_id is None and kind:
            count = _count(_as_int(count, "count"), "count", 1, 20)
            kind = str(kind)
            if kind not in {"cafe", "vendor", "all"}:
                raise ClarificationNeeded("Which kind of contact should I message?")
            targets = [
                contact
                for contact in self.context.contacts.values()
                if contact.kind == kind or kind == "all"
            ]
            targets = [
                contact
                for contact in targets
                if contact.status not in {"confirmed", "declined", "withdrawn"}
            ]
            targets.sort(key=lambda item: (item.kind, item.contact_id))
            targets = targets[:count]
            if not targets:
                raise ClarificationNeeded(
                    "There is no one to message yet. Ask me to find contacts first."
                )
            if not text:
                raise ClarificationNeeded("What should I tell them?")
            contacted = []
            for contact in targets:
                contact.add_message(
                    "agent",
                    text,
                    day=self.context.day,
                    subject=f"Message to {contact.name}",
                )
                self._emit(
                    "message_sent",
                    contact_id=contact.contact_id,
                    name=contact.name,
                    subject=f"Message to {contact.name}",
                    body=text,
                )
                if contact.status == "discovered":
                    contact.status = "contacted"
                contact.next_action = "awaiting reply"
                contacted.append({"contact_id": contact.contact_id, "name": contact.name})
            self.context.status = "sourcing"
            names = ", ".join(item["name"] for item in contacted)
            return (
                f"Stored simulated messages to {names}. No real message left this machine.",
                {"contacted": contacted, "body": text, "simulated": True},
            )

        contact = self._resolve_contact(contact_id)
        if not text:
            raise ClarificationNeeded(f"What should I tell {contact.name}?")
        contact.add_message(
            "agent",
            text,
            day=self.context.day,
            subject=f"Message to {contact.name}",
        )
        self._emit(
            "message_sent",
            contact_id=contact.contact_id,
            name=contact.name,
            subject=f"Message to {contact.name}",
            body=text,
        )
        if contact.status == "discovered":
            contact.status = "contacted"
        contact.next_action = "awaiting reply"
        self.context.status = "sourcing"
        return (
            f"Stored a simulated message to {contact.name}. No real message left this machine.",
            {"contact_id": contact.contact_id, "body": text, "simulated": True},
        )

    def _tool_check_replies(
        self,
        contact_id: str | None = None,
        days: int = 0,
        **_,
    ) -> tuple[str, dict]:
        days = _count(_as_int(days, "days"), "days", 0, 30)
        if days:
            self.context.day += days

        if contact_id:
            contacts = [self._resolve_contact(contact_id)]
        else:
            contacts = [
                contact
                for contact in self.context.contacts.values()
                if contact.status in {"contacted", "interested", "tentative", "meeting_requested"}
            ]
        if not contacts:
            raise ClarificationNeeded(
                "No one is waiting for a reply. Contact a candidate first, or say "
                "'next day' after someone has been contacted."
            )

        replies: list[dict] = []
        waiting: list[dict] = []
        for contact in contacts:
            profile = self._profile_for(contact)
            state = CounterpartyState.from_dict(
                self.context.counterparty_states.get(contact.contact_id)
            )
            if state.phase == "closed":
                waiting.append(
                    {"contact_id": contact.contact_id, "reason": "the conversation is closed"}
                )
                self._emit(
                    "counterparty_waiting",
                    contact_id=contact.contact_id,
                    name=contact.name,
                    reason="the conversation is closed",
                )
                continue
            if state.next_due_day is not None and self.context.day < state.next_due_day:
                reason = f"the next reply is due on day {state.next_due_day}"
                waiting.append(
                    {
                        "contact_id": contact.contact_id,
                        "reason": reason,
                    }
                )
                self._emit(
                    "counterparty_waiting",
                    contact_id=contact.contact_id,
                    name=contact.name,
                    reason=reason,
                    expected_day=state.next_due_day,
                )
                continue
            if (
                contact.messages
                and contact.messages[-1].get("role") == "contact"
                and state.next_due_day is None
            ):
                waiting.append(
                    {
                        "contact_id": contact.contact_id,
                        "reason": "they are waiting for your answer",
                    }
                )
                self._emit(
                    "counterparty_waiting",
                    contact_id=contact.contact_id,
                    name=contact.name,
                    reason="they are waiting for your answer",
                )
                continue

            state.next_due_day = None
            reply = self.simulator.reply(profile, state, contact.messages)
            state.absorb(reply)
            if reply.delay_days and reply.act in {"delay", "incomplete", "no_response"}:
                state.next_due_day = self.context.day + max(1, reply.delay_days)
                self._emit(
                    "counterparty_waiting",
                    contact_id=contact.contact_id,
                    name=contact.name,
                    reason=f"the next reply is due on day {state.next_due_day}",
                    expected_day=state.next_due_day,
                )
            self.context.counterparty_states[contact.contact_id] = state.to_dict()

            if reply.text:
                contact.add_message(
                    "contact",
                    reply.text,
                    day=self.context.day,
                    subject=f"{contact.name} reply",
                )
                self._emit(
                    "message_received",
                    contact_id=contact.contact_id,
                    name=contact.name,
                    act=reply.act,
                    text=reply.text,
                    offer_inr=reply.offer_inr,
                )
            self._apply_counterparty_reply(contact, profile, reply)
            replies.append(
                {
                    "contact_id": contact.contact_id,
                    "name": contact.name,
                    "reply": reply.to_dict(),
                }
            )

        lines = []
        for row in replies:
            reply = row["reply"]
            if reply["text"]:
                lines.append(f"- {row['name']} ({reply['act']}): {reply['text']}")
            else:
                lines.append(f"- {row['name']}: no reply yet.")
            if reply["offer_inr"] is not None:
                lines.append(
                    f"  Recorded {_inr(reply['offer_inr'])} as tentative, not confirmed."
                )
            if reply["act"] == "meeting_request":
                lines.append("  A simulated meeting is waiting for your approval.")
        for row in waiting:
            contact = self.context.contacts[row["contact_id"]]
            lines.append(f"- {contact.name}: {row['reason']}.")

        if replies:
            message = "Simulated replies:\n" + "\n".join(lines)
        else:
            message = "No replies are due yet.\n" + "\n".join(lines)
        if self.context.pending is not None:
            message += f"\n\nPending approval: {self.context.pending.summary}."
        return message, {
            "day": self.context.day,
            "replies": replies,
            "waiting": waiting,
            "simulated": True,
        }

    def _profile_for(self, contact: Contact) -> CounterpartyProfile:
        profile = self.counterparties.get(contact.contact_id)
        if profile is not None:
            return profile
        meta = dict(contact.meta or {})
        if contact.kind == "vendor":
            meta.setdefault("vendor_id", contact.contact_id)
            meta.setdefault("name", contact.name)
            profile = profile_from_vendor(meta)
        else:
            meta.setdefault("cafe_id", contact.contact_id)
            meta.setdefault("name", contact.name)
            if "budget_range" not in meta:
                # A contact created by hand has no directory row. Use a narrow simulated
                # range rather than inventing the event's private budget.
                meta["budget_range"] = [5000, 20000]
            profile = profile_from_cafe(meta)
        self.counterparties[contact.contact_id] = profile
        return profile

    def _apply_counterparty_reply(
        self,
        contact: Contact,
        profile: CounterpartyProfile,
        reply,
    ) -> None:
        if reply.act in {"counteroffer", "accept"}:
            offer = self._record_counterparty_offer(contact, profile, reply)
            contact.status = (
                "tentative"
                if "needs_internal_approval" in reply.flags
                or profile.requires_internal_approval
                else "interested"
            )
            contact.next_action = "review the offer, then allocate or approve"
            self.context.status = "sourcing"
            summary = self.context.plan.summary()
            self._emit(
                "ledger_updated",
                contact_id=contact.contact_id,
                offer_inr=reply.offer_inr,
                offer_status=offer.status if offer is not None else None,
                confirmed_inr=summary.confirmed_inr,
                tentative_inr=summary.tentative_inr,
            )
            return

        if reply.act == "meeting_request":
            previous = contact.status
            contact.status = "meeting_requested"
            contact.next_action = "meeting awaiting approval"
            if self.context.pending is None:
                day = self.context.day + 1
                self.context.pending = Approval(
                    approval_id=f"meeting:{contact.contact_id}:{day}",
                    kind="schedule_meeting",
                    summary=f"propose a simulated meeting with {contact.name} on day {day}",
                    payload={
                        "contact_id": contact.contact_id,
                        "preferred_day": day,
                        "previous_status": previous,
                        "preferences": ", ".join(reply.meeting_slots),
                        "simulated": True,
                    },
                )
                self.context.status = "awaiting_approval"
                self._emit(
                    "meeting_proposed",
                    contact_id=contact.contact_id,
                    slots=list(reply.meeting_slots),
                    approval=self.context.pending.summary_row(),
                )
                self._emit(
                    "approval_requested",
                    approval=self.context.pending.summary_row(),
                )
            return

        if reply.act == "reject":
            self._close_counterparty_offer(contact, "rejected")
            contact.status = "declined"
            contact.next_action = "declined"
            self.context.status = "sourcing"
            self._emit(
                "ledger_updated",
                contact_id=contact.contact_id,
                confirmed_inr=self.context.plan.summary().confirmed_inr,
                tentative_inr=self.context.plan.summary().tentative_inr,
            )
            return
        if reply.act == "withdraw":
            self._close_counterparty_offer(contact, "withdrawn")
            contact.status = "withdrawn"
            contact.next_action = "withdrawn"
            self.context.status = "sourcing"
            summary = self.context.plan.summary()
            self._emit(
                "ledger_updated",
                contact_id=contact.contact_id,
                confirmed_inr=summary.confirmed_inr,
                tentative_inr=summary.tentative_inr,
                shortfall_inr=summary.shortfall_inr,
                slots_open=summary.slots_open,
            )
            return
        if reply.act in {"question", "incomplete", "info"}:
            if contact.status == "discovered":
                contact.status = "contacted"
            contact.next_action = (
                "answer their questions" if reply.questions else "continue the conversation"
            )
            return
        contact.next_action = "waiting for a reply"

    def _close_counterparty_offer(self, contact: Contact, status: str):
        """Remove a withdrawn or rejected counterparty from live sponsorship money."""
        plan = self.context.plan
        for offer in plan.offers:
            if offer.sponsor_id != contact.contact_id:
                continue
            if offer.status in {"withdrawn", "rejected"}:
                continue
            if status == "rejected" and offer.status != "confirmed":
                plan.reject(offer.offer_id)
                offer.note = "declined by the simulated counterparty"
            else:
                plan.withdraw(offer.offer_id)
            contact.offer_inr = None
            contact.slot_id = None
            return offer
        return None

    def _record_counterparty_offer(
        self,
        contact: Contact,
        profile: CounterpartyProfile,
        reply,
    ):
        if reply.offer_inr is None:
            return None
        plan = self.context.plan
        plan.add_sponsor(
            contact.contact_id,
            contact.name,
            category=contact.kind,
            fit_score=contact.fit_score,
        )
        existing = next(
            (
                offer
                for offer in plan.offers
                if offer.sponsor_id == contact.contact_id
                and offer.status not in {"withdrawn", "rejected", "confirmed"}
            ),
            None,
        )
        if existing is not None and existing.status in {"approved", "confirmed"}:
            contact.offer_inr = existing.amount_inr
            return existing

        deliverables = reply.deliverables or profile.deliverables
        conditions = tuple(reply.flags)
        if existing is not None:
            plan.revise_offer(
                existing.offer_id,
                amount_inr=reply.offer_inr,
                status="tentative",
                note=f"{profile.persona} (simulated)",
            )
            existing.deliverables = tuple(deliverables)
            existing.conditions = conditions
            offer = existing
        else:
            offer = plan.add_offer(
                f"offer_{contact.contact_id}",
                contact.contact_id,
                reply.offer_inr,
                status="tentative",
                deliverables=deliverables,
                conditions=conditions,
                note=f"{profile.persona} (simulated)",
            )
        contact.offer_inr = reply.offer_inr
        return offer

    def _tool_schedule_meeting(
        self,
        contact_id: str | None = None,
        preferences: str = "",
        **_,
    ) -> tuple[str, dict]:
        if self.context.pending is not None:
            raise ClarificationNeeded(
                f"There is already a pending approval: {self.context.pending.summary}"
            )
        contact = self._resolve_contact(contact_id)
        proposed_day = self.context.day + 1
        approval = Approval(
            approval_id=f"meeting:{contact.contact_id}:{proposed_day}",
            kind="schedule_meeting",
            summary=f"propose a simulated meeting with {contact.name} on day {proposed_day}",
            payload={
                "contact_id": contact.contact_id,
                "preferred_day": proposed_day,
                "previous_status": contact.status,
                "preferences": preferences,
                "simulated": True,
            },
        )
        self.context.pending = approval
        contact.status = "meeting_requested"
        contact.next_action = "awaiting operator approval"
        self.context.status = "awaiting_approval"
        self._emit("meeting_proposed", contact_id=contact.contact_id, approval=approval.summary_row())
        self._emit("approval_requested", approval=approval.summary_row())
        message = (
            f"Proposed a simulated meeting with {contact.name} on day {proposed_day}. "
            "Nothing is booked until you approve it."
        )
        return message, {"approval": approval.summary_row()}

    # ---- allocation --------------------------------------------------------------

    def _tool_allocate_sponsor(
        self,
        offer_id: str | None = None,
        slot_id: str | None = None,
        **_,
    ) -> tuple[str, dict]:
        if self.context.pending is not None:
            raise ClarificationNeeded(
                f"There is already a pending approval: {self.context.pending.summary}"
            )
        plan = self.context.plan
        if not plan.offers:
            raise ClarificationNeeded(
                "There are no sponsor offers yet. Record an offer or contact a cafe first."
            )
        offer = self._resolve_offer(offer_id)
        if offer.status == "confirmed":
            return (
                f"{self._sponsor_name(offer.sponsor_id)} is already confirmed. "
                "No second confirmation was made."
            ), {"offer_id": offer.offer_id, "already_confirmed": True}
        if offer.status in {"withdrawn", "rejected"}:
            raise ClarificationNeeded(
                f"{self._sponsor_name(offer.sponsor_id)}'s offer is {offer.status}."
            )

        plan.propose()
        allocation = next(
            (
                item
                for item in plan.allocations
                if item.offer_id == offer.offer_id
                and item.status in {"proposed", "approved"}
                and (slot_id is None or item.slot_id == slot_id)
            ),
            None,
        )
        if allocation is None:
            existing = next(
                (
                    item
                    for item in plan.allocations
                    if item.offer_id == offer.offer_id
                    and item.status in {"proposed", "approved"}
                ),
                None,
            )
            if existing is not None:
                raise ClarificationNeeded(
                    f"{self._sponsor_name(offer.sponsor_id)} is proposed for "
                    f"{existing.slot_id}, not {slot_id}."
                )
            raise ClarificationNeeded(
                f"No open slot can hold {_inr(offer.amount_inr)} for "
                f"{self._sponsor_name(offer.sponsor_id)} without breaking a slot minimum."
            )

        plan.approve(offer.offer_id)
        contact = self.context.contacts.get(offer.sponsor_id)
        if contact is not None:
            contact.status = "reserved"
            contact.offer_inr = offer.amount_inr
            contact.slot_id = allocation.slot_id
            contact.next_action = "awaiting operator approval"
        approval = Approval(
            approval_id=f"confirm:{offer.offer_id}:{allocation.slot_id}",
            kind="confirm_allocations",
            summary=(
                f"confirm {self._sponsor_name(offer.sponsor_id)} for "
                f"{allocation.slot_id} at {_inr(offer.amount_inr)}"
            ),
            payload={
                "offers": [
                    {
                        "offer_id": offer.offer_id,
                        "slot_id": allocation.slot_id,
                        "sponsor_id": offer.sponsor_id,
                        "sponsor_name": self._sponsor_name(offer.sponsor_id),
                        "amount_inr": offer.amount_inr,
                    }
                ],
                "simulated": True,
            },
        )
        self.context.pending = approval
        self.context.status = "awaiting_approval"
        self._emit("approval_requested", approval=approval.summary_row())
        message = (
            f"Proposed {self._sponsor_name(offer.sponsor_id)} for {allocation.slot_id} "
            f"at {_inr(offer.amount_inr)}. The slot is reserved, not confirmed. "
            "Approve to confirm the allocation."
        )
        return message, {"approval": approval.summary_row(), "objective": asdict(plan.summary())}

    # ---- small helpers -----------------------------------------------------------

    def _resolve_contact(self, contact_id: str | None) -> Contact:
        if contact_id:
            contact = self.context.contacts.get(contact_id)
            if contact is not None:
                return contact
            lowered = str(contact_id).lower()
            for candidate in self.context.contacts.values():
                if candidate.name.lower() == lowered or lowered in candidate.name.lower():
                    return candidate
            known = ", ".join(
                f"{item.contact_id} ({item.name})" for item in self.context.contacts.values()
            ) or "none"
            raise ClarificationNeeded(
                f"I do not know the contact {contact_id!r}. Known contacts: {known}."
            )
        if len(self.context.contacts) == 1:
            return next(iter(self.context.contacts.values()))
        if not self.context.contacts:
            raise ClarificationNeeded(
                "There are no contacts yet. Ask me to find cafes or vendors first."
            )
        known = ", ".join(
            f"{item.contact_id} ({item.name})" for item in self.context.contacts.values()
        )
        raise ClarificationNeeded(f"Which contact do you mean? Known contacts: {known}.")

    def _resolve_offer(self, offer_id: str | None = None):
        plan = self.context.plan
        if offer_id:
            for offer in plan.offers:
                if offer.offer_id == offer_id:
                    return offer
            contact = self.context.contacts.get(offer_id)
            if contact is not None:
                for offer in plan.offers:
                    if offer.sponsor_id == contact.contact_id:
                        return offer
            for contact in self.context.contacts.values():
                if contact.name.lower() in str(offer_id).lower():
                    for offer in plan.offers:
                        if offer.sponsor_id == contact.contact_id:
                            return offer
            raise ClarificationNeeded(f"I do not know the offer {offer_id!r}.")
        active = [
            offer
            for offer in plan.offers
            if offer.status not in {"confirmed", "withdrawn", "rejected"}
        ]
        if not active:
            raise ClarificationNeeded("Every offer is already closed or confirmed.")
        return max(active, key=lambda offer: (offer.amount_inr, offer.offer_id))

    def _sponsor_name(self, sponsor_id: str) -> str:
        contact = self.context.contacts.get(sponsor_id)
        return contact.name if contact else sponsor_id

    # ---- approval ----------------------------------------------------------------

    def _tool_approve(self, **_):
        if self.context.pending is not None:
            pending = self.context.pending
            if pending.kind == "confirm_allocations":
                confirmed = []
                for item in pending.payload.get("offers", []):
                    allocation = self.context.plan.confirm(
                        item["offer_id"], item["slot_id"]
                    )
                    contact = self.context.contacts.get(item["sponsor_id"])
                    if contact is not None:
                        contact.status = "confirmed"
                        contact.offer_inr = allocation.amount_inr
                        contact.slot_id = allocation.slot_id
                        contact.next_action = ""
                    confirmed.append(
                        {
                            "offer_id": item["offer_id"],
                            "slot_id": allocation.slot_id,
                            "amount_inr": allocation.amount_inr,
                        }
                    )
                pending.status = "approved"
                self.context.pending = None
                summary = self.context.plan.summary()
                self.context.status = (
                    "approved"
                    if summary.shortfall_inr == 0
                    and summary.slots_filled >= summary.required_stalls
                    else "sourcing"
                )
                self._emit(
                    "ledger_updated",
                    confirmed_inr=summary.confirmed_inr,
                    tentative_inr=summary.tentative_inr,
                    shortfall_inr=summary.shortfall_inr,
                    slots_filled=summary.slots_filled,
                )
                message = (
                    f"Approved. Confirmed {_inr(summary.confirmed_inr)} of "
                    f"{_inr(summary.target_inr)}; shortfall {_inr(summary.shortfall_inr)}; "
                    f"stalls filled {summary.slots_filled}/{summary.required_stalls}."
                )
                return message, {"confirmed": confirmed, "objective": asdict(summary)}

            if pending.kind == "schedule_meeting":
                contact = self._resolve_contact(pending.payload.get("contact_id"))
                contact.meeting = {
                    "day": pending.payload.get("preferred_day", self.context.day + 1),
                    "status": "confirmed",
                    "simulated": True,
                }
                contact.status = "meeting_scheduled"
                contact.next_action = ""
                pending.status = "approved"
                self.context.pending = None
                self.context.status = "sourcing"
                self._emit(
                    "meeting_confirmed",
                    contact_id=contact.contact_id,
                    name=contact.name,
                    meeting=copy.deepcopy(contact.meeting),
                )
                return (
                    f"Meeting with {contact.name} confirmed for day "
                    f"{contact.meeting['day']} (simulated; no calendar was touched)."
                ), {"meeting": copy.deepcopy(contact.meeting)}

            if pending.kind == "plan_version":
                return self._commit_plan_version(pending)

        if self.context.review is not None and self.context.review.status == "awaiting_approval":
            return self._commit_plan_version(None)

        raise ClarificationNeeded(
            "Nothing is awaiting approval. Current status: " + self.context.status + "."
        )

    def _commit_plan_version(self, pending: Approval | None) -> tuple[str, dict]:
        review = self.context.review
        if review is None:
            raise ClarificationNeeded("There is no plan version to approve.")
        review.approve()
        refs = review.commit()
        self.context.plan = review.sponsorship_plan or self.context.plan

        confirmed = []
        for offer in self.context.plan.offers:
            if offer.status != "approved":
                continue
            allocation = next(
                (
                    item
                    for item in self.context.plan.allocations
                    if item.offer_id == offer.offer_id and item.status == "approved"
                ),
                None,
            )
            if allocation is None:
                continue
            done = self.context.plan.confirm(offer.offer_id, allocation.slot_id)
            contact = self.context.contacts.get(offer.sponsor_id)
            if contact is not None:
                contact.status = "confirmed"
                contact.offer_inr = done.amount_inr
                contact.slot_id = done.slot_id
                contact.next_action = ""
            confirmed.append(
                {
                    "offer_id": offer.offer_id,
                    "slot_id": done.slot_id,
                    "amount_inr": done.amount_inr,
                }
            )

        if pending is not None:
            pending.status = "approved"
        self.context.pending = None
        summary = self.context.plan.summary()
        self.context.status = "approved"
        self._emit(
            "ledger_updated",
            version=review.current.version,
            confirmed_inr=summary.confirmed_inr,
            tentative_inr=summary.tentative_inr,
            shortfall_inr=summary.shortfall_inr,
        )
        message = (
            f"Approved plan version {review.current.version}. Committed "
            f"{len(refs)} side-effect reference(s); confirmed sponsorship is now "
            f"{_inr(summary.confirmed_inr)} of {_inr(summary.target_inr)}."
        )
        return message, {
            "version": review.current.version,
            "refs": refs,
            "confirmed": confirmed,
            "objective": asdict(summary),
        }

    def _tool_reject(self, reason: str = "", **_):
        if self.context.pending is not None:
            pending = self.context.pending
            if pending.kind == "confirm_allocations":
                self._release_pending(pending)
                pending.status = "rejected"
                self.context.pending = None
                self.context.status = "sourcing"
                summary = self.context.plan.summary()
                self._emit(
                    "ledger_updated",
                    confirmed_inr=summary.confirmed_inr,
                    tentative_inr=summary.tentative_inr,
                    shortfall_inr=summary.shortfall_inr,
                )
                return (
                    "Rejected the allocation proposal. The slot is open again and "
                    "nothing was confirmed."
                ), {"released": pending.payload.get("offers", [])}
            if pending.kind == "schedule_meeting":
                contact = self._resolve_contact(pending.payload.get("contact_id"))
                contact.meeting = {
                    "day": pending.payload.get("preferred_day"),
                    "status": "declined",
                    "simulated": True,
                }
                contact.status = pending.payload.get("previous_status", "contacted")
                contact.next_action = "meeting declined"
                pending.status = "rejected"
                self.context.pending = None
                self.context.status = "sourcing"
                return f"Rejected the meeting proposal with {contact.name}.", {
                    "meeting": copy.deepcopy(contact.meeting)
                }
            if pending.kind == "plan_version":
                pending.status = "rejected"
                self.context.pending = None
                return self._revise_from_rejection(reason or "operator rejected the plan")

        if self.context.review is not None and self.context.review.status == "awaiting_approval":
            return self._revise_from_rejection(reason or "operator rejected the plan")

        raise ClarificationNeeded("There is nothing to reject right now.")

    def _release_pending(self, pending: Approval) -> None:
        for item in pending.payload.get("offers", []):
            offer = next(
                (
                    candidate
                    for candidate in self.context.plan.offers
                    if candidate.offer_id == item.get("offer_id")
                ),
                None,
            )
            if offer is None or offer.status == "confirmed":
                continue
            offer.status = "interested"
            for allocation in self.context.plan.allocations:
                if (
                    allocation.offer_id == offer.offer_id
                    and allocation.status in {"proposed", "approved"}
                ):
                    allocation.status = "released"
                    for slot in self.context.plan.slots:
                        if slot.slot_id == allocation.slot_id and slot.status != "filled":
                            slot.status = "open"
                            slot.sponsor_id = None
                            slot.offer_id = None
            contact = self.context.contacts.get(offer.sponsor_id)
            if contact is not None:
                contact.status = "interested"
                contact.next_action = "offer released"

    # ---- revision ----------------------------------------------------------------

    def _tool_request_changes(
        self,
        reason: str = "operator requested changes",
        track: str = "all",
        max_advance_pct: int | None = None,
        exclude_contact_ids=(),
        min_offer_inr: int | None = None,
        objective_changes: dict | None = None,
        **params,
    ) -> tuple[str, dict]:
        if track not in TRACKS:
            raise ClarificationNeeded(f"Unknown track {track!r}.")
        if self.context.pending is not None:
            if self.context.pending.kind == "confirm_allocations":
                self._release_pending(self.context.pending)
            self.context.pending.status = "cancelled"
            self.context.pending = None

        if self.context.review is None:
            self.context.review = PlanReview(
                event=self.context.event,
                catering=[],
                sponsorship=self._sponsorship_rows(),
                sponsorship_plan=self.context.plan,
                day=self.context.day,
            )
        else:
            self.context.review.event = self.context.event
            self.context.review.sponsorship_plan = self.context.plan
            self.context.review.sponsorship = self._sponsorship_rows()
            self.context.review.day = self.context.day

        changes = dict(objective_changes or {})
        if changes and self.context.plan.objective.allocation_mode == "equal":
            target = changes.get(
                "target_inr", self.context.plan.objective.target_inr
            )
            stalls = changes.get(
                "required_stalls", self.context.plan.objective.required_stalls
            )
            if target % stalls:
                raise ClarificationNeeded(
                    "The objective uses equal allocation and the new target does not "
                    "divide evenly. Say 'flexible' if you want to change the mode."
                )
            changes["per_stall_target_inr"] = target // stalls

        self.context.review.request_changes(
            reason,
            track=track,
            exclude_sponsor_ids=tuple(exclude_contact_ids or ()),
            max_advance_pct=max_advance_pct,
            min_offer_inr=min_offer_inr,
            objective_changes=changes,
        )
        try:
            version = self.context.review.revise()
        except (RevisionError, ObjectiveError) as exc:
            if self.context.review.status == "revising":
                self.context.review.status = "changes_requested"
            raise ClarificationNeeded(
                f"The revision request is recorded, but it cannot be built yet: {exc}"
            ) from exc

        self.context.plan = self.context.review.sponsorship_plan or self.context.plan
        self.context.pending = Approval(
            approval_id=f"plan:{version.version}",
            kind="plan_version",
            summary=f"approve plan version {version.version}: {reason}",
            payload={"version": version.version, "supersedes": version.supersedes},
        )
        self.context.status = "awaiting_approval"
        self._emit(
            "plan_revised",
            version=version.version,
            reason=reason,
            changes=list(version.changes),
            supersedes=version.supersedes,
        )
        self._emit(
            "approval_requested",
            approval=self.context.pending.summary_row(),
        )
        detail = "; ".join(version.changes)
        message = (
            f"Revision v{version.version} is ready and awaiting approval. "
            f"Reason: {reason}. Changes: {detail}. The unaffected track was preserved."
        )
        return message, {
            "version": version.version,
            "changes": list(version.changes),
            "approval": self.context.pending.summary_row(),
        }

    def _revise_from_rejection(self, reason: str) -> tuple[str, dict]:
        return self._tool_request_changes(
            reason=reason,
            track="all",
            objective_changes={},
        )

    def _sponsorship_rows(self) -> list[dict]:
        return [
            {
                "cafe_id": offer.sponsor_id,
                "offer_id": offer.offer_id,
                "offer_inr": offer.amount_inr,
                "status": offer.status,
            }
            for offer in self.context.plan.offers
            if offer.status not in {"withdrawn", "rejected"}
        ]

    # ---- reporting and control ---------------------------------------------------

    def _tool_get_status(self, **_):
        message = self.context.status_text()
        return message, self.context.status_summary()

    def _tool_list_contacts(self, **_):
        if not self.context.contacts:
            raise ClarificationNeeded(
                "There are no contacts yet. Ask me to find cafes or vendors first."
            )
        rows = []
        for contact in self.context.contacts.values():
            rows.append(contact.summary())
        lines = ["Contacts (simulated):"]
        for row in sorted(rows, key=lambda item: (item["kind"], item["contact_id"])):
            line = (
                f"- {row['contact_id']} {row['name']} ({row['kind']}): "
                f"{row['status']}, fit {row['fit_score']}"
            )
            if row["offer_inr"] is not None:
                line += f", offer {_inr(row['offer_inr'])}"
            lines.append(line)
        return "\n".join(lines), {"contacts": rows}

    def _tool_help(self, **_):
        message = (
            "I can: set or update the sponsorship objective; discover cafes or "
            "catering vendors; prepare simulated outreach to cafes and caterers, send a "
            "follow-up and show a conversation; check for simulated replies; propose a sponsor allocation or "
            "a meeting; request a plan revision; show status; retry the last failed step; "
            "and approve or reject a pending proposal. Nothing is sent, booked or confirmed "
            "without approval."
        )
        return message, {"tools": list(INTENT_NAMES)}

    def _tool_retry_last(self, **_):
        """Re-run the most recent failed tool, with the same arguments.

        The retry repeats only a local, simulated operation. It cannot confirm money,
        book a meeting or send a message on its own because those tools still create a
        pending approval rather than a commitment.
        """
        failed = None
        for entry in reversed(self.context.tool_calls):
            if entry.get("ok", True):
                continue
            if entry.get("tool") in {"retry_last", "tool_retry_last"}:
                continue
            failed = entry
            break
        if failed is None:
            return (
                "There is no failed step to retry. Nothing was changed.",
                {"retried": False, "reason": "no_failure"},
            )

        attempt = 1 + sum(
            1
            for entry in self.context.tool_calls
            if entry.get("tool") == failed.get("tool")
            and entry.get("args") == failed.get("args")
        )
        tool = str(failed.get("tool"))
        args = copy.deepcopy(failed.get("args") or {})
        try:
            retry_intent = Intent(tool, args)
        except OperatorError:
            return (
                f"I cannot retry `{tool}` because it is not an allowed tool.",
                {"retried": False, "reason": "unknown_tool", "tool": tool},
            )
        self._emit("tool_retry_started", tool=tool, attempt=attempt, args=_safe_payload(args))
        reply = self.execute(retry_intent)
        last_ok = bool(self.context.tool_calls[-1].get("ok", True))
        self._emit("tool_retried", tool=tool, attempt=attempt, ok=last_ok)
        prefix = "Retried the failed step" if last_ok else "The retry still failed"
        return f"{prefix} (`{tool}`). {reply}", {
            "retried": True,
            "tool": tool,
            "ok": last_ok,
        }

    def _tool_cancel(self, reason: str = "operator cancelled", **_):
        if self.context.review is not None and self.context.review.status == "committed":
            raise ClarificationNeeded("The plan is already committed and cannot be cancelled.")
        if self.context.review is not None:
            self.context.review.cancel(reason)
        if self.context.pending is not None:
            self.context.pending.status = "cancelled"
            self.context.pending = None
        self.context.status = "cancelled"
        return f"Cancelled the working plan: {reason}.", {"status": "cancelled"}

    def _tool_clarify(self, question: str | None = None, **_):
        return (
            question
            or "I need one more detail before I can act. What would you like me to do?"
        ), {"clarification": True}

    # ---- optional LLM interpretation --------------------------------------------

    def _llm_interpret(self, instruction: str) -> list[Intent]:
        summary = self.context.status_summary()
        user = (
            f"Instruction:\n{instruction}\n\n"
            f"Current context:\n{json.dumps(summary, default=str)[:3000]}"
        )
        try:
            text = llm.chat(
                "operator",
                OPERATOR_PROMPT,
                user,
                schema=INTENT_SCHEMA,
                seed=f"operator:{len(self.context.conversation)}",
                client=self.client,
            )
            data = json.loads(text)
        except Exception:
            return []
        raw = data.get("intents") if isinstance(data, dict) else None
        if not isinstance(raw, list):
            return []
        intents = []
        for item in raw[:5]:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if name not in INTENT_NAMES:
                continue
            params = _coerce_params(item, instruction)
            intents.append(Intent(name, params, source="llm"))
        return intents


# --------------------------------------------------------------------------- helpers

def _as_int(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        try:
            value = int(value)
        except (TypeError, ValueError) as exc:
            raise ClarificationNeeded(f"{label} must be a whole number.") from exc
    return value


def _safe_payload(value, depth: int = 0):
    """A small JSON-safe copy of a tool argument or result for the activity feed."""
    if depth > 4:
        return "..."
    if isinstance(value, dict):
        return {
            str(key): _safe_payload(item, depth + 1)
            for key, item in list(value.items())[:40]
        }
    if isinstance(value, (list, tuple)):
        return [_safe_payload(item, depth + 1) for item in list(value)[:20]]
    if isinstance(value, str):
        return value if len(value) <= 240 else value[:237] + "..."
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:240]


def _next_action_text(value: str) -> str:
    return {
        "ask_keep_sourcing_or_stop": "the target is met; ask whether to keep sourcing",
        "ask_raise_value_or_revise_target": "stalls are full but revenue is short; raise value or revise the target",
        "find_more_sponsors": "find more sponsors",
        "fill_remaining_slots": "fill the remaining slots",
    }.get(value, value.replace("_", " "))


def _fit_reason(cafe: dict) -> str:
    parts = cafe.get("components") or {}
    detail = ", ".join(f"{key}={value}" for key, value in parts.items())
    gate = "reaches the target" if cafe.get("reaches_target", True) else "below the target"
    return f"fit {cafe.get('score', 0)} ({detail}); {gate}"


def _coerce_params(item: dict, instruction: str) -> dict:
    params = {}
    for key in ("contact_id", "offer_id", "slot_id", "reason", "track", "body", "kind"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            params[key] = value.strip()
    for key in ("amount_inr", "stalls", "limit", "count", "max_advance_pct", "days"):
        value = item.get(key)
        if isinstance(value, bool) or value is None:
            continue
        try:
            params[key] = int(value)
        except (TypeError, ValueError):
            continue
    if isinstance(item.get("equal"), bool):
        params["equal"] = item["equal"]
    if params.get("track") not in TRACKS:
        params.pop("track", None)
    changes = item.get("objective_changes")
    if isinstance(changes, dict):
        clean = {}
        for key in ("target_inr", "required_stalls"):
            try:
                if key in changes:
                    clean[key] = int(changes[key])
            except (TypeError, ValueError):
                continue
        if clean:
            params["objective_changes"] = clean
    if item.get("name") == "reject" and "reason" not in params:
        params["reason"] = instruction
    if item.get("name") == "clarify" and isinstance(item.get("question"), str):
        params["question"] = item["question"]
    return params


# --------------------------------------------------------------------------- llm schema

OPERATOR_PROMPT = """You translate one instruction from an event organiser into zero or
more allowed actions. Return JSON only, in exactly this shape:
{"intents": [{"name": "<intent>", "amount_inr": 0, "stalls": 0, "contact_id": "",
              "offer_id": "", "slot_id": "", "reason": "", "track": "all",
              "limit": 0, "count": 0, "equal": false, "max_advance_pct": 0,
              "kind": "cafe", "objective_changes": {}}]}

Allowed intents:
- set_objective / update_objective: change the total sponsorship target or stall count.
- discover_cafes / discover_vendors: find candidates. Discovery never contacts anyone.
- contact_cafe: prepare simulated outreach to a contact or the top discovered cafes.
- contact_vendor: prepare simulated outreach to a caterer or the discovered caterers.
- send_message: store a simulated follow-up message to one contact, or to a kind of
  contact when contact_id is empty and kind is set.
- check_replies: let simulated counterparties answer, or advance the day.
- get_conversation: read a stored thread.
- schedule_meeting: propose a simulated meeting. It always needs approval.
- allocate_sponsor: reserve an offer in a slot. It always needs approval.
- request_changes: revise a plan with a reason. Use for rejection, "too expensive" or
  "find alternatives".
- reject / approve: answer a pending proposal only.
- retry_last: repeat the most recent failed tool with the same arguments.
- get_status / list_contacts / cancel / help / clarify.

Rules:
- The total sponsorship target is one number, not a per-stall amount.
- Never claim an offer is confirmed. Only the code can confirm after approval.
- Do not invent contact ids, offer ids, money or tools.
- Keep the existing objective unless the instruction changes it.
- If the instruction is ambiguous, return exactly one clarify intent.
"""

INTENT_SCHEMA = {
    "type": "object",
    "properties": {
        "intents": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "enum": list(INTENT_NAMES)},
                    "amount_inr": {"type": "integer"},
                    "stalls": {"type": "integer"},
                    "contact_id": {"type": "string"},
                    "offer_id": {"type": "string"},
                    "slot_id": {"type": "string"},
                    "reason": {"type": "string"},
                    "track": {"type": "string", "enum": list(TRACKS)},
                    "limit": {"type": "integer"},
                    "count": {"type": "integer"},
                    "days": {"type": "integer"},
                    "body": {"type": "string"},
                    "kind": {"type": "string", "enum": ["cafe", "vendor", "all"]},
                    "equal": {"type": "boolean"},
                    "max_advance_pct": {"type": "integer"},
                    "objective_changes": {"type": "object"},
                    "question": {"type": "string"},
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["intents"],
    "additionalProperties": False,
}
