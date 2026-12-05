"""Plan versions and the rejection -> revision loop.

V1 treated a rejection as the end of the workflow. V2 treats it as a change
request: the reason is recorded with the plan version, only the affected track is
rebuilt, the unaffected track is preserved, and the revised plan goes back to
awaiting approval. A prior approval is explicitly invalidated when a newer
version supersedes it, and committing the same version twice creates no duplicate
side-effect references.

The model is deterministic and independent of the UI. Later the operator agent
and the page can drive `request_changes()` and `revise()` directly.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict

from src.event_spec import track_budget
from src.objective import SponsorshipPlan
from src.rules import quote_flags, shortlist

PLAN_STATES = frozenset(
    {
        "draft",
        "awaiting_approval",
        "changes_requested",
        "revising",
        "approved",
        "committed",
        "cancelled",
        "superseded",
    }
)
TRACKS = frozenset({"catering", "sponsorship", "all"})


class RevisionError(ValueError):
    """Raised when a revision request or transition is not allowed."""


def _text(value, label: str) -> str:
    value = str(value or "").strip()
    if not value:
        raise RevisionError(f"{label} cannot be empty")
    return value


def _optional_money(value, label: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RevisionError(f"{label} must be a whole number of rupees, zero or more")
    return value


@dataclass
class RevisionRequest:
    reason: str
    track: str = "all"
    exclude_vendor_ids: tuple[str, ...] = ()
    exclude_sponsor_ids: tuple[str, ...] = ()
    max_advance_pct: int | None = None
    max_total_inr: int | None = None
    over_budget_tolerance_inr: int = 0
    min_offer_inr: int | None = None
    new_quotes: tuple[dict, ...] = ()
    objective_changes: dict = field(default_factory=dict)
    note: str = ""

    def __post_init__(self):
        self.reason = _text(self.reason, "revision reason")
        if self.track not in TRACKS:
            raise RevisionError(f"unknown track {self.track!r}")
        self.exclude_vendor_ids = tuple(str(item) for item in self.exclude_vendor_ids)
        self.exclude_sponsor_ids = tuple(str(item) for item in self.exclude_sponsor_ids)
        self.new_quotes = tuple(copy.deepcopy(dict(quote)) for quote in self.new_quotes)
        self.objective_changes = dict(self.objective_changes)
        if self.max_advance_pct is not None:
            if not isinstance(self.max_advance_pct, int) or not 0 <= self.max_advance_pct <= 100:
                raise RevisionError("max_advance_pct must be an integer between 0 and 100")
        self.max_total_inr = _optional_money(self.max_total_inr, "max_total_inr")
        self.over_budget_tolerance_inr = _optional_money(
            self.over_budget_tolerance_inr, "over_budget_tolerance_inr"
        ) or 0
        self.min_offer_inr = _optional_money(self.min_offer_inr, "min_offer_inr")


@dataclass
class PlanVersion:
    version: int
    status: str
    catering: tuple[dict, ...]
    sponsorship: tuple[dict, ...]
    changes: tuple[str, ...] = ()
    reason: str = ""
    objective_summary: dict | None = None
    supersedes: int | None = None
    created_day: int = 0
    approved: bool = False
    committed: bool = False

    def __post_init__(self):
        if self.status not in PLAN_STATES | {"awaiting_approval"}:
            raise RevisionError(f"unknown plan status {self.status!r}")


@dataclass
class PlanReview:
    """The current plan plus every version and change request behind it."""

    event: dict
    catering: list[dict]
    sponsorship: list[dict]
    catering_pool: list[dict] | None = None
    sponsorship_plan: SponsorshipPlan | None = None
    day: int = 0
    versions: list[PlanVersion] = field(default_factory=list)
    request: RevisionRequest | None = None
    status: str = "draft"
    history: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self.catering = [copy.deepcopy(dict(quote)) for quote in self.catering]
        self.sponsorship = [copy.deepcopy(dict(item)) for item in self.sponsorship]
        if self.catering_pool is None:
            self.catering_pool = copy.deepcopy(self.catering)
        else:
            self.catering_pool = [copy.deepcopy(dict(quote)) for quote in self.catering_pool]
        if not self.versions:
            self.versions.append(
                PlanVersion(
                    version=1,
                    status="awaiting_approval",
                    catering=tuple(copy.deepcopy(self.catering)),
                    sponsorship=tuple(copy.deepcopy(self.sponsorship)),
                    objective_summary=self._objective_summary(),
                    created_day=self.day,
                )
            )
            self.status = "awaiting_approval"
            self._record("plan_created", version=1)

    # ---- state -------------------------------------------------------------------------

    @property
    def current(self) -> PlanVersion:
        return self.versions[-1]

    def _record(self, action: str, **details) -> None:
        self.history.append({"day": self.day, "action": action, **details})

    def _objective_summary(self) -> dict | None:
        if self.sponsorship_plan is None:
            return None
        return asdict(self.sponsorship_plan.summary())

    def _track_affected(self, name: str) -> bool:
        return self.request is not None and self.request.track in {name, "all"}

    # ---- request and revise ------------------------------------------------------------

    def request_changes(
        self,
        reason: str,
        *,
        track: str = "all",
        exclude_vendor_ids=(),
        exclude_sponsor_ids=(),
        max_advance_pct: int | None = None,
        max_total_inr: int | None = None,
        over_budget_tolerance_inr: int = 0,
        min_offer_inr: int | None = None,
        new_quotes=(),
        objective_changes: dict | None = None,
        note: str = "",
    ) -> RevisionRequest:
        """Record why the human rejected the plan and which track may change."""
        if self.status in {"committed", "cancelled"}:
            raise RevisionError(f"cannot revise a {self.status} plan")
        if self.request is not None:
            raise RevisionError("a revision request is already open")
        request = RevisionRequest(
            reason=reason,
            track=track,
            exclude_vendor_ids=exclude_vendor_ids,
            exclude_sponsor_ids=exclude_sponsor_ids,
            max_advance_pct=max_advance_pct,
            max_total_inr=max_total_inr,
            over_budget_tolerance_inr=over_budget_tolerance_inr,
            min_offer_inr=min_offer_inr,
            new_quotes=new_quotes,
            objective_changes=objective_changes or {},
            note=note,
        )
        self.request = request
        self.status = "changes_requested"
        self.current.status = "changes_requested"
        self._record("changes_requested", version=self.current.version, **asdict(request))
        return request

    def revise(self) -> PlanVersion:
        """Build the next plan version, rebuilding only the affected track."""
        if self.request is None:
            raise RevisionError("there is no open revision request")
        if self.status != "changes_requested":
            raise RevisionError(f"cannot revise while the plan is {self.status}")

        request = self.request
        self.status = "revising"
        prior = self.current
        changes = [f"reason: {request.reason}"]

        if request.track in {"catering", "all"}:
            catering, catering_changes = self._revise_catering(request)
            changes.extend(catering_changes)
            if request.new_quotes:
                known = {quote["vendor_id"] for quote in self.catering_pool}
                for quote in request.new_quotes:
                    if quote["vendor_id"] not in known:
                        self.catering_pool.append(copy.deepcopy(quote))
                        known.add(quote["vendor_id"])
        else:
            catering = copy.deepcopy(self.catering)
            changes.append("catering: unchanged")

        if request.track in {"sponsorship", "all"}:
            sponsorship, sponsorship_changes = self._revise_sponsorship(request)
            changes.extend(sponsorship_changes)
        else:
            sponsorship = copy.deepcopy(self.sponsorship)
            changes.append("sponsorship: unchanged")

        prior.status = "superseded"
        if prior.approved:
            prior.approved = False
            changes.append(f"version {prior.version} approval is no longer valid")

        version = PlanVersion(
            version=prior.version + 1,
            status="awaiting_approval",
            catering=tuple(copy.deepcopy(catering)),
            sponsorship=tuple(copy.deepcopy(sponsorship)),
            changes=tuple(changes),
            reason=request.reason,
            objective_summary=self._objective_summary(),
            supersedes=prior.version,
            created_day=self.day,
        )
        self.versions.append(version)
        self.catering = copy.deepcopy(catering)
        self.sponsorship = copy.deepcopy(sponsorship)
        self.request = None
        self.status = "awaiting_approval"
        self._record("revision_created", version=version.version, supersedes=prior.version)
        return version

    def _revise_catering(self, request: RevisionRequest) -> tuple[list[dict], list[str]]:
        people = max(1, int(self.event.get("people", 1)))
        cap = request.max_total_inr
        if cap is None:
            cap = track_budget(self.event, "catering")
        excludes = set(request.exclude_vendor_ids)
        limits = {}
        if request.max_advance_pct is not None:
            limits["max_advance_pct"] = request.max_advance_pct
        if request.over_budget_tolerance_inr:
            limits["over_budget_tolerance_inr"] = request.over_budget_tolerance_inr

        candidates = []
        seen = set()
        for quote in [*self.catering_pool, *request.new_quotes]:
            vendor_id = quote.get("vendor_id")
            if not vendor_id or vendor_id in excludes or vendor_id in seen:
                continue
            advance = quote.get("advance_pct")
            if (
                request.max_advance_pct is not None
                and advance is not None
                and advance > request.max_advance_pct
            ):
                continue
            if quote["price_per_head"] * people > cap:
                continue
            flags = quote_flags(quote, self.event, "catering", limits)
            if flags:
                continue
            seen.add(vendor_id)
            candidates.append({**quote, "flags": flags})

        revised = shortlist(candidates)
        changes = []
        excluded = sorted(excludes)
        if excluded:
            changes.append(f"catering: excluded {', '.join(excluded)}")
        if request.new_quotes:
            changes.append(f"catering: added {len(request.new_quotes)} alternative(s)")
        if request.max_advance_pct is not None:
            changes.append(f"catering: advance limit now {request.max_advance_pct}%")
        if request.max_total_inr is None:
            changes.append(f"catering: budget preserved at Rs {cap}")
        else:
            changes.append(f"catering: total cap Rs {cap}")
        changes.append(f"catering: {len(revised)} eligible quote(s)")
        return revised, changes

    def _revise_sponsorship(self, request: RevisionRequest) -> tuple[list[dict], list[str]]:
        excludes = set(request.exclude_sponsor_ids)
        sponsors = [
            copy.deepcopy(item)
            for item in self.sponsorship
            if (item.get("cafe_id") or item.get("sponsor_id")) not in excludes
        ]
        if request.min_offer_inr is not None:
            sponsors = [
                item
                for item in sponsors
                if (item.get("offer_inr") or item.get("amount_inr") or 0)
                >= request.min_offer_inr
            ]

        changes = []
        if excludes:
            changes.append(f"sponsorship: excluded {', '.join(sorted(excludes))}")
        if request.min_offer_inr is not None:
            changes.append(f"sponsorship: minimum offer now Rs {request.min_offer_inr}")
        if request.objective_changes:
            if self.sponsorship_plan is None:
                raise RevisionError(
                    "objective_changes need a sponsorship_plan on this review"
                )
            self.sponsorship_plan.revise_objective(**request.objective_changes)
            self.sponsorship_plan.propose()
            detail = ", ".join(
                f"{key}={value}" for key, value in request.objective_changes.items()
            )
            changes.append(f"sponsorship: objective updated ({detail})")
        else:
            changes.append("sponsorship: offers preserved")
        return sponsors, changes

    # ---- approval and commit -----------------------------------------------------------

    def approve(self) -> PlanVersion:
        if self.status != "awaiting_approval":
            raise RevisionError(f"cannot approve while the plan is {self.status}")
        version = self.current
        version.approved = True
        version.status = "approved"
        self.status = "approved"
        self._record("plan_approved", version=version.version)
        return version

    def commit(self) -> list[str]:
        """Return side-effect refs once. A second commit returns an empty list."""
        if self.status == "committed" and self.current.committed:
            return []
        if self.status != "approved":
            raise RevisionError(f"cannot commit while the plan is {self.status}")
        version = self.current
        if version.committed:
            return []
        refs = []
        for quote in version.catering:
            refs.append(f"book:{quote['vendor_id']}")
        for sponsor in version.sponsorship:
            key = sponsor.get("cafe_id") or sponsor.get("sponsor_id") or "sponsor"
            refs.append(f"confirm:{key}")
        version.committed = True
        version.status = "committed"
        self.status = "committed"
        self._record("plan_committed", version=version.version, refs=refs)
        return refs

    def cancel(self, reason: str = "operator cancelled") -> PlanVersion:
        if self.status == "committed":
            raise RevisionError("cannot cancel a committed plan")
        version = self.current
        version.status = "cancelled"
        self.status = "cancelled"
        self._record("plan_cancelled", version=version.version, reason=reason)
        return version

    # ---- reporting ---------------------------------------------------------------------

    def change_log(self) -> list[dict]:
        return [
            {
                "version": version.version,
                "status": version.status,
                "supersedes": version.supersedes,
                "reason": version.reason,
                "changes": list(version.changes),
                "approved": version.approved,
                "committed": version.committed,
            }
            for version in self.versions
        ]
