"""The shared budget ledger. Whole rupees, plain arithmetic, stored in SQLite. No LLM math."""
import csv
import sqlite3
import threading
from pathlib import Path

from src.event_spec import track_budget

# How each kind of entry moves the confirmed balance. Tentative money never counts.
SIGNS = {"funds": 1, "sponsorship_confirmed": 1, "sponsorship_tentative": 0, "commitment": -1}


class LedgerError(Exception):
    pass


class Ledger:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # The ledger is shared by the parallel branches of one event: several sponsorship
        # threads may confirm or promise money at the same time. check_same_thread=False
        # lets the one connection cross threads; an RLock serialises the statements, so two
        # branches cannot read the same balance and both think a commitment fits. RLock (not
        # Lock) because the public methods call one another (commit -> balance -> entries).
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, timeout=10, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """CREATE TABLE IF NOT EXISTS ledger_entries (
                           id INTEGER PRIMARY KEY AUTOINCREMENT,
                           kind TEXT NOT NULL,
                           track TEXT NOT NULL DEFAULT '',
                           amount INTEGER NOT NULL CHECK (amount >= 0),
                           ref TEXT NOT NULL UNIQUE,
                           note TEXT NOT NULL DEFAULT ''
                       )"""
                )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---- reading ----

    def entries(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, kind, track, amount, ref, note FROM ledger_entries ORDER BY id"
            )
            return [dict(row) for row in rows]

    def balance(self) -> int:
        """Confirmed money only: funds and confirmed sponsorship, minus commitments."""
        with self._lock:
            return sum(SIGNS[e["kind"]] * e["amount"] for e in self.entries())

    def tentative(self) -> int:
        """Money promised but not confirmed. It is tracked, and it is never spendable."""
        with self._lock:
            return sum(e["amount"] for e in self.entries() if e["kind"] == "sponsorship_tentative")

    def sponsorship_income(self) -> int:
        """Confirmed sponsorship only. Tentative promises are deliberately excluded."""
        with self._lock:
            return sum(e["amount"] for e in self.entries() if e["kind"] == "sponsorship_confirmed")

    def sponsorship_for(self, event: dict, cafe_id: str) -> int:
        """The confirmed amount from one cafe, or 0. Safe to call on every replay."""
        with self._lock:
            row = self._find(f"sponsor:{event['name']}:{cafe_id}")
            return row["amount"] if row and row["kind"] == "sponsorship_confirmed" else 0

    def committed(self, track: str | None = None) -> int:
        with self._lock:
            return sum(
                e["amount"]
                for e in self.entries()
                if e["kind"] == "commitment" and (track is None or e["track"] == track)
            )

    def committed_vendors(self, track: str) -> list[str]:
        with self._lock:
            return [e["note"] for e in self.entries() if e["kind"] == "commitment" and e["track"] == track]

    def remaining_in_track(self, event: dict, track: str) -> int:
        with self._lock:
            return track_budget(event, track) - self.committed(track)

    # ---- writing ----

    def _find(self, ref: str):
        with self._lock:
            return self._conn.execute(
                "SELECT kind, track, amount FROM ledger_entries WHERE ref = ?", (ref,)
            ).fetchone()

    def add(self, kind: str, amount: int, *, ref: str, track: str = "", note: str = "") -> bool:
        """Record an entry. Returns False if the same entry was already recorded (safe to replay)."""
        with self._lock:
            if kind not in SIGNS:
                raise LedgerError(f"unknown kind {kind!r}")
            if not isinstance(amount, int) or isinstance(amount, bool) or amount < 0:
                raise LedgerError("amount must be a whole number of rupees, zero or more")
            existing = self._find(ref)
            if existing:
                if (existing["kind"], existing["amount"], existing["track"]) == (kind, amount, track):
                    return False
                raise LedgerError(f"{ref} was already recorded with different details")
            with self._conn:
                self._conn.execute(
                    "INSERT INTO ledger_entries (kind, track, amount, ref, note) VALUES (?, ?, ?, ?, ?)",
                    (kind, track, amount, ref, note),
                )
            return True

    def ensure_funds(self, event: dict) -> bool:
        """The event budget is the starting money. Recorded once, however often this runs."""
        with self._lock:
            return self.add("funds", event["budget_inr"], ref=f"funds:{event['name']}", note="event budget")

    def commit(self, event: dict, track: str, vendor_id: str, amount: int, *, over_track_ok=False) -> bool:
        """Commit money to a vendor. Replaying the same commitment is a no-op."""
        with self._lock:
            ref = f"commit:{track}:{vendor_id}"
            if self._find(ref):  # replay (or a conflicting amount, which add() refuses)
                return self.add("commitment", amount, ref=ref, track=track, note=vendor_id)
            if amount > self.balance():
                raise LedgerError(f"not enough confirmed money: Rs {amount} needed, Rs {self.balance()} left")
            if not over_track_ok and amount > self.remaining_in_track(event, track):
                raise LedgerError(
                    f"over the {track} budget: Rs {amount} needed, "
                    f"Rs {self.remaining_in_track(event, track)} left in the track"
                )
            return self.add("commitment", amount, ref=ref, track=track, note=vendor_id)

    def confirm_sponsorship(self, event: dict, cafe_id: str, amount: int) -> bool:
        """Record confirmed sponsorship income. Replaying the same confirmation is a no-op.

        This is income, so it uses its own kind and its own reference. It raises the
        confirmed balance, but it never touches a spend track's budget: sponsorship does
        not silently widen what catering may spend.
        """
        with self._lock:
            return self.add(
                "sponsorship_confirmed",
                amount,
                ref=f"sponsor:{event['name']}:{cafe_id}",
                track="sponsorship",
                note=cafe_id,
            )

    def promise_sponsorship(
        self, event: dict, cafe_id: str, amount: int, *, round_no: int = 1
    ) -> bool:
        """Record a tentative promise. Its sign is 0, so it cannot be spent."""
        with self._lock:
            return self.add(
                "sponsorship_tentative",
                amount,
                ref=f"sponsor-tentative:{event['name']}:{cafe_id}:{round_no}",
                track="sponsorship",
                note=cafe_id,
            )

    def export_csv(self, path: str) -> int:
        """Write every entry with a running balance. Returns the final balance."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            running = 0
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "kind", "track", "amount", "ref", "note", "balance_after"])
                for entry in self.entries():
                    running += SIGNS[entry["kind"]] * entry["amount"]
                    writer.writerow(
                        [entry["id"], entry["kind"], entry["track"], entry["amount"],
                         entry["ref"], entry["note"], running]
                    )
        return running
