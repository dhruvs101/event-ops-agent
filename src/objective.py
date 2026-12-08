"""Deterministic sponsorship objective, stall slots, offers and allocation.

V2 separates three things that V1 collapsed into one number:

    total revenue target  !=  number of stalls  !=  amount per sponsor

A target of Rs 50,000 across three stalls is one objective and three slots. It is
not Rs 50,000 per stall and it is not automatically split three ways. Offers are
allocated by fit and amount, confirmed money is counted separately from tentative
and potential money, and a shortfall is always reported against the target.

Money is whole rupees, kept as ints. No LLM performs this arithmetic. Nothing in
this module writes to the ledger or the UI: it is the pure business model that the
operator agent, graphs and page will share.
"""
from __future__ import annotations

from dataclasses import dataclass, field

CURRENCY = "INR"

POTENTIAL_STATUSES = frozenset({"discovered", "contacted", "interested", "negotiating"})
TENTATIVE_STATUSES = frozenset({"tentative"})
APPROVED_STATUSES = frozenset({"approved"})
CONFIRMED_STATUSES = frozenset({"confirmed"})
CLOSED_STATUSES = frozenset({"withdrawn", "rejected"})
OFFER_STATUSES = (
    POTENTIAL_STATUSES
    | TENTATIVE_STATUSES
    | APPROVED_STATUSES
    | CONFIRMED_STATUSES
    | CLOSED_STATUSES
)

ALLOCATION_MODES = frozenset({"flexible", "equal"})
SLOT_STATUSES = frozenset({"open", "reserved", "filled", "closed"})
ALLOCATION_STATUSES = frozenset({"proposed", "approved", "confirmed", "released"})


class ObjectiveError(ValueError):
    """Raised when an objective, slot, offer or allocation would break the model."""


def _money(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ObjectiveError(f"{label} must be a whole number of rupees")
    if value < 0:
        raise ObjectiveError(f"{label} cannot be negative")
    return value


def _positive(value, label: str) -> int:
    value = _money(value, label)
    if value < 1:
        raise ObjectiveError(f"{label} must be at least 1")
    return value


def _text(value, label: str) -> str:
    value = str(value or "").strip()
    if not value:
        raise ObjectiveError(f"{label} cannot be empty")
    return value


@dataclass
class SponsorshipObjective:
    """The event-level sponsorship goal.

    `required_stalls` is independent of `target_inr`. Equal allocation is only
    allowed when the caller asks for it explicitly and states the per-stall amount.
    """

    event_id: str
    target_inr: int
    required_stalls: int
    allocation_mode: str = "flexible"
    currency: str = CURRENCY
    per_stall_target_inr: int | None = None
    min_offer_inr: int = 0
    slot_minimums: dict[str, int] = field(default_factory=dict)
    sponsor_types: tuple[str, ...] = ("cafes",)
    constraints: tuple[str, ...] = (
        "no_double_booking",
        "no_commitment_without_approval",
        "confirmed_never_exceeds_valid_offers",
    )
    status: str = "sourcing"

    def __post_init__(self):
        self.event_id = _text(self.event_id, "event_id")
        self.target_inr = _money(self.target_inr, "target_inr")
        self.required_stalls = _positive(self.required_stalls, "required_stalls")
        self.min_offer_inr = _money(self.min_offer_inr, "min_offer_inr")
        if self.currency != CURRENCY:
            raise ObjectiveError(f"unsupported currency {self.currency!r}")
        if self.allocation_mode not in ALLOCATION_MODES:
            raise ObjectiveError(f"unknown allocation mode {self.allocation_mode!r}")
        if self.per_stall_target_inr is not None:
            self.per_stall_target_inr = _money(
                self.per_stall_target_inr, "per_stall_target_inr"
            )
        if self.allocation_mode == "equal":
            if self.per_stall_target_inr is None:
                raise ObjectiveError(
                    "equal allocation needs an explicit per_stall_target_inr; "
                    "the target is never divided silently"
                )
            if self.per_stall_target_inr * self.required_stalls != self.target_inr:
                raise ObjectiveError(
                    "equal allocation must add up exactly: "
                    "per_stall_target_inr x required_stalls == target_inr"
                )
        self.slot_minimums = {
            _text(slot_id, "slot id"): _money(amount, f"minimum for {slot_id}")
            for slot_id, amount in dict(self.slot_minimums).items()
        }
        self.sponsor_types = tuple(self.sponsor_types) or ("cafes",)
        self.constraints = tuple(self.constraints)
        if not self.constraints:
            raise ObjectiveError("an objective needs at least one constraint")

    @classmethod
    def from_event(
        cls,
        event: dict,
        *,
        required_stalls: int | None = None,
        allocation_mode: str | None = None,
        per_stall_target_inr: int | None = None,
        min_offer_inr: int | None = None,
        slot_minimums: dict[str, int] | None = None,
    ) -> "SponsorshipObjective":
        """Build the objective from the event brief, with optional overrides.

        Existing V1 specs only have `sponsorship_target_inr`, so the missing stall
        count defaults to one rather than inventing extra capacity.
        """
        stalls = event.get("sponsorship_required_stalls", 1)
        mode = event.get("sponsorship_allocation_mode", "flexible")
        per_stall = event.get("sponsorship_per_stall_inr")
        floor = event.get("sponsorship_min_inr", 0)
        minimums = event.get("sponsorship_slot_minimums", {})

        if required_stalls is not None:
            stalls = required_stalls
        if allocation_mode is not None:
            mode = allocation_mode
        if per_stall_target_inr is not None:
            per_stall = per_stall_target_inr
        if min_offer_inr is not None:
            floor = min_offer_inr
        if slot_minimums is not None:
            minimums = slot_minimums

        return cls(
            event_id=event.get("name", "event"),
            target_inr=event.get("sponsorship_target_inr", 0) or 0,
            required_stalls=stalls or 1,
            allocation_mode=mode or "flexible",
            per_stall_target_inr=per_stall,
            min_offer_inr=floor or 0,
            slot_minimums=minimums or {},
        )

    def revised(self, **changes) -> "SponsorshipObjective":
        """A validated copy with some fields changed. The original is left intact."""
        values = {
            "event_id": self.event_id,
            "target_inr": self.target_inr,
            "required_stalls": self.required_stalls,
            "allocation_mode": self.allocation_mode,
            "currency": self.currency,
            "per_stall_target_inr": self.per_stall_target_inr,
            "min_offer_inr": self.min_offer_inr,
            "slot_minimums": dict(self.slot_minimums),
            "sponsor_types": tuple(self.sponsor_types),
            "constraints": tuple(self.constraints),
            "status": self.status,
        }
        values.update(changes)
        return SponsorshipObjective(**values)


@dataclass
class Sponsor:
    sponsor_id: str
    name: str
    category: str = "cafe"
    fit_score: int = 0
    contact_status: str = "discovered"

    def __post_init__(self):
        self.sponsor_id = _text(self.sponsor_id, "sponsor_id")
        self.name = _text(self.name, "sponsor name")
        self.category = _text(self.category, "sponsor category")


@dataclass
class StallSlot:
    slot_id: str
    package_type: str = "standard"
    capacity: int = 1
    status: str = "open"
    sponsor_id: str | None = None
    offer_id: str | None = None
    min_inr: int = 0

    def __post_init__(self):
        self.slot_id = _text(self.slot_id, "slot_id")
        self.package_type = _text(self.package_type, "package_type")
        self.capacity = _positive(self.capacity, f"capacity for {self.slot_id}")
        self.min_inr = _money(self.min_inr, f"minimum for {self.slot_id}")
        if self.status not in SLOT_STATUSES:
            raise ObjectiveError(f"unknown slot status {self.status!r}")


@dataclass
class SponsorOffer:
    offer_id: str
    sponsor_id: str
    amount_inr: int
    status: str = "interested"
    deliverables: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()
    version: int = 1
    note: str = ""

    def __post_init__(self):
        self.offer_id = _text(self.offer_id, "offer_id")
        self.sponsor_id = _text(self.sponsor_id, "sponsor_id")
        self.amount_inr = _money(self.amount_inr, "offer amount")
        if self.status not in OFFER_STATUSES:
            raise ObjectiveError(f"unknown offer status {self.status!r}")
        if self.version < 1:
            raise ObjectiveError("offer version must be at least 1")
        self.deliverables = tuple(self.deliverables)
        self.conditions = tuple(self.conditions)


@dataclass
class Allocation:
    allocation_id: str
    slot_id: str
    offer_id: str
    sponsor_id: str
    amount_inr: int
    status: str = "proposed"

    def __post_init__(self):
        self.allocation_id = _text(self.allocation_id, "allocation_id")
        self.slot_id = _text(self.slot_id, "slot_id")
        self.offer_id = _text(self.offer_id, "offer_id")
        self.sponsor_id = _text(self.sponsor_id, "sponsor_id")
        self.amount_inr = _money(self.amount_inr, "allocation amount")
        if self.status not in ALLOCATION_STATUSES:
            raise ObjectiveError(f"unknown allocation status {self.status!r}")


@dataclass
class SponsorshipSummary:
    event_id: str
    target_inr: int
    currency: str
    required_stalls: int
    slots_filled: int
    slots_reserved: int
    slots_open: int
    potential_inr: int
    tentative_inr: int
    approved_inr: int
    confirmed_inr: int
    shortfall_inr: int
    remaining_capacity: int
    revenue_status: str
    slot_status: str
    next_action: str | None


def make_slots(objective: SponsorshipObjective) -> list[StallSlot]:
    """One slot per required stall. The first slot is premium by default.

    A slot's minimum comes from `objective.slot_minimums`, falling back to the
    objective's overall floor. Equal mode adds the explicit per-stall target.
    """
    slots = []
    for index in range(1, objective.required_stalls + 1):
        slot_id = f"slot_{index}"
        package = "premium" if index == 1 else "standard"
        minimum = objective.slot_minimums.get(slot_id, objective.min_offer_inr)
        if objective.allocation_mode == "equal" and objective.per_stall_target_inr is not None:
            minimum = max(minimum, objective.per_stall_target_inr)
        slots.append(
            StallSlot(
                slot_id=slot_id,
                package_type=package,
                min_inr=minimum,
            )
        )
    return slots


@dataclass
class SponsorshipPlan:
    """The mutable working set for one event's sponsorship objective."""

    objective: SponsorshipObjective
    sponsors: dict[str, Sponsor] = field(default_factory=dict)
    slots: list[StallSlot] = field(default_factory=list)
    offers: list[SponsorOffer] = field(default_factory=list)
    allocations: list[Allocation] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)

    def __post_init__(self):
        if not self.slots:
            self.slots = make_slots(self.objective)

    # ---- lookups -----------------------------------------------------------------------

    def _offer(self, offer_id: str) -> SponsorOffer:
        for offer in self.offers:
            if offer.offer_id == offer_id:
                return offer
        raise ObjectiveError(f"unknown offer {offer_id!r}")

    def _slot(self, slot_id: str) -> StallSlot:
        for slot in self.slots:
            if slot.slot_id == slot_id:
                return slot
        raise ObjectiveError(f"unknown slot {slot_id!r}")

    def _allocation_for(self, offer_id: str, *, live_only: bool = False) -> Allocation | None:
        for allocation in self.allocations:
            if allocation.offer_id != offer_id:
                continue
            if live_only and allocation.status == "released":
                continue
            return allocation
        return None

    def _record(self, action: str, **details) -> None:
        self.history.append({"action": action, **details})

    # ---- sponsors and offers -----------------------------------------------------------

    def add_sponsor(
        self,
        sponsor_id: str,
        name: str | None = None,
        *,
        category: str = "cafe",
        fit_score: int = 0,
    ) -> Sponsor:
        if sponsor_id in self.sponsors:
            return self.sponsors[sponsor_id]
        sponsor = Sponsor(
            sponsor_id=sponsor_id,
            name=name or sponsor_id,
            category=category,
            fit_score=int(fit_score),
        )
        self.sponsors[sponsor_id] = sponsor
        self._record("sponsor_added", sponsor_id=sponsor_id, name=sponsor.name)
        return sponsor

    def add_offer(
        self,
        offer_id: str,
        sponsor_id: str,
        amount_inr: int,
        *,
        status: str = "interested",
        deliverables=(),
        conditions=(),
        note: str = "",
    ) -> SponsorOffer:
        if any(offer.offer_id == offer_id for offer in self.offers):
            raise ObjectiveError(f"offer {offer_id!r} already exists")
        if sponsor_id not in self.sponsors:
            self.add_sponsor(sponsor_id)
        offer = SponsorOffer(
            offer_id=offer_id,
            sponsor_id=sponsor_id,
            amount_inr=amount_inr,
            status=status,
            deliverables=deliverables,
            conditions=conditions,
            note=note,
        )
        self.offers.append(offer)
        self._record(
            "offer_added",
            offer_id=offer_id,
            sponsor_id=sponsor_id,
            amount_inr=offer.amount_inr,
            status=offer.status,
        )
        return offer

    def revise_offer(
        self,
        offer_id: str,
        *,
        amount_inr: int | None = None,
        status: str | None = None,
        note: str | None = None,
    ) -> SponsorOffer:
        """Record a negotiated revision or a status change, keeping a version trail."""
        offer = self._offer(offer_id)
        if offer.status in CONFIRMED_STATUSES and status not in (None, "confirmed"):
            raise ObjectiveError("a confirmed offer cannot change without a withdrawal")
        before = {"version": offer.version, "amount_inr": offer.amount_inr, "status": offer.status}
        if amount_inr is not None:
            offer.amount_inr = _money(amount_inr, "offer amount")
        if status is not None:
            if status not in OFFER_STATUSES:
                raise ObjectiveError(f"unknown offer status {status!r}")
            offer.status = status
        if note is not None:
            offer.note = note
        offer.version += 1
        self._record(
            "offer_revised",
            offer_id=offer_id,
            before=before,
            after={
                "version": offer.version,
                "amount_inr": offer.amount_inr,
                "status": offer.status,
            },
        )
        return offer

    # ---- allocation --------------------------------------------------------------------

    def propose(self) -> list[Allocation]:
        """Allocate eligible offers to open slots, highest amount first.

        Proposed allocations are recomputed on every call. Approved and confirmed
        allocations are locked, so replanning can never move committed money or
        double-book a slot.
        """
        self.allocations = [
            allocation
            for allocation in self.allocations
            if allocation.status in {"approved", "confirmed"}
        ]
        locked_slots = {allocation.slot_id for allocation in self.allocations}
        locked_offers = {allocation.offer_id for allocation in self.allocations}

        free_slots = [
            slot
            for slot in self.slots
            if slot.slot_id not in locked_slots and slot.status in {"open", "reserved"}
        ]
        # A premium slot with a higher minimum is filled first, so a large offer is
        # not spent on a standard slot while the premium slot stays empty.
        free_slots.sort(key=lambda slot: (-slot.min_inr, slot.slot_id))

        candidates = [
            offer
            for offer in self.offers
            if offer.status not in CLOSED_STATUSES | CONFIRMED_STATUSES
            and offer.offer_id not in locked_offers
        ]
        candidates.sort(key=lambda offer: (-offer.amount_inr, -offer.version, offer.offer_id))

        proposed = []
        used = set()
        for slot in free_slots:
            pick = next(
                (
                    offer
                    for offer in candidates
                    if offer.offer_id not in used and offer.amount_inr >= slot.min_inr
                ),
                None,
            )
            if pick is None:
                continue
            used.add(pick.offer_id)
            proposed.append(
                Allocation(
                    allocation_id=f"alloc:{slot.slot_id}:{pick.offer_id}",
                    slot_id=slot.slot_id,
                    offer_id=pick.offer_id,
                    sponsor_id=pick.sponsor_id,
                    amount_inr=pick.amount_inr,
                    status="proposed",
                )
            )
        self.allocations.extend(proposed)
        self._record("allocation_proposed", count=len(proposed))
        return proposed

    def approve(self, offer_id: str) -> SponsorOffer:
        """Approve an offer in principle. It still does not count as confirmed money."""
        offer = self._offer(offer_id)
        if offer.status in CLOSED_STATUSES:
            raise ObjectiveError(f"cannot approve a {offer.status} offer")
        if offer.status in CONFIRMED_STATUSES:
            return offer
        offer.status = "approved"
        for allocation in self.allocations:
            if allocation.offer_id == offer_id and allocation.status == "proposed":
                allocation.status = "approved"
                slot = self._slot(allocation.slot_id)
                slot.status = "reserved"
                slot.sponsor_id = offer.sponsor_id
                slot.offer_id = offer.offer_id
        self._record("offer_approved", offer_id=offer_id, amount_inr=offer.amount_inr)
        return offer

    def confirm(self, offer_id: str, slot_id: str | None = None) -> Allocation:
        """Confirm an approved offer into one slot. Idempotent."""
        offer = self._offer(offer_id)
        if offer.status in CLOSED_STATUSES:
            raise ObjectiveError(f"cannot confirm a {offer.status} offer")

        existing = self._allocation_for(offer_id, live_only=True)
        if existing is not None and existing.status == "confirmed":
            if slot_id is not None and existing.slot_id != slot_id:
                raise ObjectiveError(
                    f"offer {offer_id} is already confirmed in {existing.slot_id}"
                )
            return existing

        if slot_id is None:
            slot_id = existing.slot_id if existing is not None else None
        if slot_id is None:
            slot_id = next(
                (
                    slot.slot_id
                    for slot in self.slots
                    if slot.status in {"open", "reserved"}
                    and slot.offer_id in (None, offer_id)
                    and offer.amount_inr >= slot.min_inr
                ),
                None,
            )
        if slot_id is None:
            raise ObjectiveError("no slot can hold this offer")

        slot = self._slot(slot_id)
        if offer.amount_inr < slot.min_inr:
            raise ObjectiveError(
                f"{slot.slot_id} needs at least Rs {slot.min_inr}; offer is Rs {offer.amount_inr}"
            )
        if slot.status == "filled" and slot.offer_id != offer_id:
            raise ObjectiveError(f"{slot.slot_id} is already filled by {slot.offer_id}")

        # A slot and an offer can each only appear once in a confirmed allocation.
        # Proposed rows may be moved; approved or confirmed rows may not.
        for allocation in self.allocations:
            if allocation.status == "released":
                continue
            if allocation.offer_id == offer_id and allocation.slot_id != slot_id:
                if allocation.status in {"approved", "confirmed"}:
                    raise ObjectiveError(
                        f"offer {offer_id} is already allocated to {allocation.slot_id}"
                    )
                allocation.status = "released"
            if allocation.slot_id == slot_id and allocation.offer_id != offer_id:
                if allocation.status in {"approved", "confirmed"}:
                    raise ObjectiveError(
                        f"{slot_id} is already committed to {allocation.offer_id}"
                    )
                allocation.status = "released"

        allocation = next(
            (
                item
                for item in self.allocations
                if item.offer_id == offer_id
                and item.slot_id == slot_id
                and item.status in {"proposed", "approved"}
            ),
            None,
        )
        if allocation is None:
            allocation = Allocation(
                allocation_id=f"alloc:{slot_id}:{offer_id}",
                slot_id=slot_id,
                offer_id=offer_id,
                sponsor_id=offer.sponsor_id,
                amount_inr=offer.amount_inr,
            )
            self.allocations.append(allocation)

        allocation.status = "confirmed"
        allocation.amount_inr = offer.amount_inr
        slot.status = "filled"
        slot.sponsor_id = offer.sponsor_id
        slot.offer_id = offer.offer_id
        offer.status = "confirmed"
        self._record(
            "offer_confirmed",
            offer_id=offer_id,
            slot_id=slot_id,
            amount_inr=offer.amount_inr,
        )
        return allocation

    def _close_offer(self, offer_id: str, status: str) -> SponsorOffer:
        """Close an offer, release its allocation and reopen any slot it held.

        This covers confirmed revenue as well as an approved or proposed offer that
        reserved a slot. A closed sponsor must not leave a ghost reservation behind.
        """
        if status not in CLOSED_STATUSES:
            raise ObjectiveError(f"{status!r} is not a closed offer status")
        offer = self._offer(offer_id)
        offer.status = status
        offer.version += 1
        for allocation in self.allocations:
            if allocation.offer_id != offer_id:
                continue
            slot = self._slot(allocation.slot_id)
            if slot.offer_id == offer_id:
                slot.status = "open"
                slot.sponsor_id = None
                slot.offer_id = None
            allocation.status = "released"
        self._record(f"offer_{status}", offer_id=offer_id)
        return offer

    def withdraw(self, offer_id: str) -> SponsorOffer:
        """Withdraw an offer, release its allocation and reopen the slot."""
        return self._close_offer(offer_id, "withdrawn")

    def reject(self, offer_id: str) -> SponsorOffer:
        """Reject an offer, release its allocation and reopen the slot."""
        return self._close_offer(offer_id, "rejected")

    # ---- objective revision ------------------------------------------------------------

    def revise_objective(self, **changes) -> SponsorshipObjective:
        """Change the target or stall count without losing offers or conversation state."""
        before = self.objective
        after = before.revised(**changes)
        existing = {slot.slot_id: slot for slot in self.slots}
        desired = make_slots(after)
        keep_ids = {slot.slot_id for slot in desired}
        removed = [slot for slot in self.slots if slot.slot_id not in keep_ids]
        blocked = {
            allocation.slot_id
            for allocation in self.allocations
            if allocation.status in {"approved", "confirmed"}
        }
        if any(slot.status == "filled" or slot.slot_id in blocked for slot in removed):
            raise ObjectiveError("cannot remove a slot that is reserved or filled")

        revised_slots = []
        for wanted in desired:
            current = existing.get(wanted.slot_id)
            if current is None:
                revised_slots.append(wanted)
                continue
            # A filled slot keeps its committed floor. Every other slot follows the
            # objective, so equal allocation cannot leave an old, lower minimum behind.
            current.min_inr = (
                max(current.min_inr, wanted.min_inr)
                if current.status == "filled"
                else wanted.min_inr
            )
            current.package_type = wanted.package_type
            revised_slots.append(current)
        self.slots = revised_slots
        self.objective = after
        self._record(
            "objective_revised",
            before={
                "target_inr": before.target_inr,
                "required_stalls": before.required_stalls,
                "allocation_mode": before.allocation_mode,
            },
            after={
                "target_inr": after.target_inr,
                "required_stalls": after.required_stalls,
                "allocation_mode": after.allocation_mode,
            },
        )
        return after

    # ---- reporting ---------------------------------------------------------------------

    def summary(self) -> SponsorshipSummary:
        objective = self.objective
        confirmed = sum(
            offer.amount_inr for offer in self.offers if offer.status in CONFIRMED_STATUSES
        )
        potential = sum(
            offer.amount_inr for offer in self.offers if offer.status in POTENTIAL_STATUSES
        )
        tentative = sum(
            offer.amount_inr for offer in self.offers if offer.status in TENTATIVE_STATUSES
        )
        approved = sum(
            offer.amount_inr for offer in self.offers if offer.status in APPROVED_STATUSES
        )
        filled = [slot for slot in self.slots if slot.status == "filled"]
        reserved = [slot for slot in self.slots if slot.status == "reserved"]
        open_slots = [slot for slot in self.slots if slot.status == "open"]
        shortfall = max(0, objective.target_inr - confirmed)
        remaining = max(0, objective.required_stalls - len(filled))

        if objective.target_inr == 0:
            revenue_status = "not_set"
        elif confirmed >= objective.target_inr:
            revenue_status = "met"
        elif confirmed == 0:
            revenue_status = "none"
        else:
            revenue_status = "short"

        if len(filled) >= objective.required_stalls:
            slot_status = "filled"
        elif filled:
            slot_status = "partial"
        else:
            slot_status = "open"

        if revenue_status == "met" and slot_status != "filled":
            next_action = "ask_keep_sourcing_or_stop"
        elif slot_status == "filled" and shortfall:
            next_action = "ask_raise_value_or_revise_target"
        elif shortfall:
            next_action = "find_more_sponsors"
        elif remaining:
            next_action = "fill_remaining_slots"
        else:
            next_action = None

        return SponsorshipSummary(
            event_id=objective.event_id,
            target_inr=objective.target_inr,
            currency=objective.currency,
            required_stalls=objective.required_stalls,
            slots_filled=len(filled),
            slots_reserved=len(reserved),
            slots_open=len(open_slots),
            potential_inr=potential,
            tentative_inr=tentative,
            approved_inr=approved,
            confirmed_inr=confirmed,
            shortfall_inr=shortfall,
            remaining_capacity=remaining,
            revenue_status=revenue_status,
            slot_status=slot_status,
            next_action=next_action,
        )


def plan_from_event(event: dict, **overrides) -> SponsorshipPlan:
    """Convenience constructor for the event brief, with optional objective overrides."""
    return SponsorshipPlan(SponsorshipObjective.from_event(event, **overrides))
