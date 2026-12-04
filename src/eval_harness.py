"""F11: run the ten failure-mode scenarios and report seven metrics.

The harness treats the workflow as a client: it builds the waiting vendor graph, ticks the
clock, answers operator interrupts from the scenario's policy, runs the track shortlist, and
confirms the cheapest vendor. It never imports a UI, and it never talks to the network in
offline mode.

Two rules keep the numbers honest:

- Every scenario is run twice. The second run restarts the process between two contacts, and
  its messages and ledger must match the control run exactly. `restart_survival` is that
  comparison, not a claim.
- Every scenario is run cold, then warm, against one cache. `llm_calls_per_event` comes from
  the cold pass; `cache_hit_rate` comes from the warm pass. Mixing them would hide both.
"""
import json
import statistics
import tempfile
import time
from datetime import date
from pathlib import Path

from src import llm
from src.classifier import classify_reply
from src.clock import Clock
from src.confirm import confirm_vendor
from src.eval_client import CATERING_LABELS, eval_client
from src.event_spec import load_event, track_budget
from src.graph import build_graph
from src.ledger import Ledger
from src.mailbox import Mailbox
from src.persistence import open_checkpointer
from src.runner import (
    decide,
    pending_payload,
    run_or_resume,
    thread_config,
    tick,
    track_thread_config,
    waiting_payload,
)
from src.state import new_thread
from src.track_graph import build_track_graph, new_track

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO_DIR = ROOT / "eval" / "scenarios"
DEFAULT_LABELS = ROOT / "eval" / "labels" / "vendor_replies.json"
BASE_EVENT = ROOT / "spec" / "event.json"

# Day 0 of the simulated calendar. The event date minus this day is the deadline in days.
EVAL_TODAY = date(2026, 12, 4)
MAX_DAYS = 60

METRIC_ORDER = (
    "closed_within_budget",
    "closed_before_deadline",
    "restart_survival",
    "classifier_macro_f1",
    "llm_calls_per_event",
    "cache_hit_rate",
    "wall_clock_per_event",
)

TARGETS = {
    "closed_within_budget": ">= 0.70",
    "closed_before_deadline": ">= 0.80",
    "restart_survival": "= 1.00",
    "classifier_macro_f1": ">= 0.80",
    "llm_calls_per_event": "<= 30",
    "cache_hit_rate": ">= 0.95",
    "wall_clock_per_event": "<= 90 s",
}


# ---------------------------------------------------------------- loading


def load_scenarios(directory=None) -> list[dict]:
    """Read and validate every scenario file, in id order."""
    path = Path(directory or DEFAULT_SCENARIO_DIR)
    scenarios = []
    for file in sorted(path.glob("*.json")):
        scenario = json.loads(file.read_text(encoding="utf-8"))
        _validate_scenario(scenario, file.name)
        scenarios.append(scenario)
    if not scenarios:
        raise ValueError(f"no scenarios in {path}")
    ids = [scenario["id"] for scenario in scenarios]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate scenario ids: {ids}")
    return sorted(scenarios, key=lambda scenario: scenario["id"])


def _validate_scenario(scenario: dict, source: str) -> None:
    required = {"id", "name", "injected", "vendors", "expect"}
    missing = required - scenario.keys()
    if missing:
        raise ValueError(f"{source} is missing: {sorted(missing)}")
    if not isinstance(scenario["vendors"], list) or not scenario["vendors"]:
        raise ValueError(f"{source}: vendors must be a non-empty list")
    for vendor in scenario["vendors"]:
        if {"vendor_id", "replies", "delay_days"} - vendor.keys():
            raise ValueError(f"{source}: a vendor needs vendor_id, replies and delay_days")
        if not isinstance(vendor["delay_days"], int) or vendor["delay_days"] < 0:
            raise ValueError(f"{source}: {vendor['vendor_id']} has a bad delay")
        if not all(isinstance(reply, str) for reply in vendor["replies"]):
            raise ValueError(f"{source}: {vendor['vendor_id']} replies must be strings")
    operator = scenario.get("operator", {})
    if operator.get("default", "reject") not in ("accept", "reject"):
        raise ValueError(f"{source}: operator.default must be accept or reject")
    if not set(operator.get("accept", [])) <= {
        vendor["vendor_id"] for vendor in scenario["vendors"]
    }:
        raise ValueError(f"{source}: operator.accept names an unknown vendor")


def load_labels(path=None) -> list[dict]:
    items = json.loads(Path(path or DEFAULT_LABELS).read_text(encoding="utf-8"))
    for item in items:
        if item.get("label") not in CATERING_LABELS:
            raise ValueError(f"unknown label in the hand-labelled set: {item.get('label')!r}")
        if "text" not in item:
            raise ValueError("every labelled reply needs text")
    return items


def build_event(scenario: dict, base_event_path=None) -> dict:
    base = load_event(str(base_event_path or BASE_EVENT))
    return {**base, **scenario.get("event", {})}


def deadline_day(event: dict) -> int:
    """The event date on the simulated calendar. Runners use whole days, never hours."""
    return (date.fromisoformat(event["date"]) - EVAL_TODAY).days


# ---------------------------------------------------------------- scripted vendors


class ScriptedVendor:
    """One reply list per vendor, indexed by how many contacts the agent has sent.

    The index comes from the conversation in the checkpoint, not from a counter in this
    object, so a restarted process resumes the same script at the same line.
    """

    def __init__(self, scripts: list[dict], sent: list[dict]):
        self.scripts = {script["vendor_id"]: script for script in scripts}
        self.sent = sent

    def send(self, vendor_id: str, kind: str, body: str) -> None:
        self.sent.append({"vendor_id": vendor_id, "kind": kind, "body": body})

    def reply(self, vendor_id: str, conversation: list[dict]) -> str:
        script = self.scripts.get(vendor_id)
        if script is None:
            return ""
        agent_turns = sum(1 for message in conversation if message.get("role") == "agent")
        index = max(0, agent_turns - 1)
        replies = script["replies"]
        if not replies:
            return ""
        return replies[index] if index < len(replies) else replies[-1]


# ---------------------------------------------------------------- one run


class _Run:
    """One scenario run against one temporary database.

    `open()` can be called again after `close()`: everything that must survive a kill lives
    in the SQLite file, the mailbox and the checkpoints. The only in-memory things are the
    sent-message log (kept on this object) and the scripted vendor, which is derivable.
    """

    def __init__(self, scenario: dict, *, client_factory, workdir: str):
        self.scenario = scenario
        self.client_factory = client_factory
        self.event_name = f"eval-{scenario['id']}"
        self.workdir = str(workdir)
        self.db = str(Path(workdir) / "run.db")
        self.event = build_event(scenario)
        self.vendor_ids = [vendor["vendor_id"] for vendor in scenario["vendors"]]
        self.delays = {
            vendor["vendor_id"]: vendor["delay_days"] for vendor in scenario["vendors"]
        }
        self.sent: list[dict] = []
        self.operator_interrupts: list[dict] = []
        self.open()

    def open(self) -> None:
        self.saver = open_checkpointer(self.db)
        self.box = Mailbox(self.db)
        self.clock = Clock(self.db)
        self.ledger = Ledger(self.db)
        self.ledger.ensure_funds(self.event)
        self.graph = build_graph(
            client=self.client_factory(),
            vendor=ScriptedVendor(self.scenario["vendors"], self.sent),
            checkpointer=self.saver,
            event=self.event,
            track="catering",
            mailbox=self.box,
            clock=self.clock,
            event_name=self.event_name,
            delay_for=lambda vendor_id: self.delays.get(vendor_id, 0),
            negotiator=self._negotiator(),
        )

    def close(self) -> None:
        self.saver.conn.close()
        self.box.conn.close()
        self.clock.conn.close()
        self.ledger.close()

    def _negotiator(self):
        policy = self.scenario.get("negotiator")
        if not policy:
            return None

        def decide(vendor_id: str, quote: dict, history: list[dict], counters_used: int) -> dict:
            if counters_used == 0:
                return {
                    "action": "counter",
                    "price_per_head": policy["price_per_head"],
                    "advance_pct": policy["advance_pct"],
                    "clamped": False,
                }
            return {"action": "escalate", "reason": "at_cap"}

        return decide

    def start(self) -> None:
        for vendor_id in self.vendor_ids:
            run_or_resume(
                self.graph,
                thread_config(self.event_name, vendor_id),
                new_thread(vendor_id),
            )

    def settle(self) -> None:
        """Tick whole days until no vendor is waiting on the mailbox or the operator."""
        for _ in range(MAX_DAYS):
            self._answer_operators()
            waiting = [
                vendor_id
                for vendor_id in self.vendor_ids
                if waiting_payload(self.graph, thread_config(self.event_name, vendor_id))
            ]
            if not waiting:
                return
            tick(
                self.graph,
                self.event_name,
                self.vendor_ids,
                self.box,
                self.clock,
                days=1,
            )
        raise RuntimeError(f"scenario {self.scenario['id']} did not settle in {MAX_DAYS} days")

    def _answer_operators(self) -> None:
        operator = self.scenario.get("operator", {})
        accept = set(operator.get("accept", []))
        default = operator.get("default", "reject")
        for vendor_id in self.vendor_ids:
            config = thread_config(self.event_name, vendor_id)
            payload = pending_payload(self.graph, config)
            if payload is None:
                continue
            decision = "accept" if vendor_id in accept else default
            decide(self.graph, config, {"decision": decision})
            self.operator_interrupts.append(
                {"vendor_id": vendor_id, "flags": list(payload["flags"])}
            )

    def finish(self) -> dict:
        quotes = []
        vendors = {}
        for vendor_id in self.vendor_ids:
            values = self.graph.get_state(thread_config(self.event_name, vendor_id)).values
            if not values:
                continue
            vendors[vendor_id] = {
                "status": values["status"],
                "quote": values.get("quote"),
                "flags": list(values.get("flags", [])),
                "renegotiations": values.get("renegotiations", 0),
            }
            if values["status"] in {"quoted", "approved_exception"} and values.get("quote"):
                quote = values["quote"]
                quotes.append(
                    {
                        "vendor_id": vendor_id,
                        "price_per_head": quote["price_per_head"],
                        "advance_pct": quote["advance_pct"],
                        "status": values["status"],
                    }
                )

        track = build_track_graph(checkpointer=self.saver)
        config = track_thread_config(self.event_name, "catering")
        _, track_state = run_or_resume(
            track, config, new_track(self.event_name, "catering", quotes)
        )
        if pending_payload(track, config) is not None:
            answer = "approve" if track_state["shortlist"] else "reject"
            track_state = decide(track, config, {"decision": answer})

        confirmed = None
        if track_state["shortlist"]:
            chosen = track_state["shortlist"][0]
            _, order = confirm_vendor(
                self.event, "catering", chosen, self.ledger, self.workdir
            )
            confirmed = {"vendor_id": chosen["vendor_id"], "total": order["total"]}

        messages = [
            dict(row)
            for row in self.box.conn.execute(
                "SELECT thread_key, body, deliver_at, ref FROM messages ORDER BY id"
            )
        ]
        ledger_entries = [
            {
                "kind": entry["kind"],
                "track": entry["track"],
                "amount": entry["amount"],
                "ref": entry["ref"],
            }
            for entry in self.ledger.entries()
        ]
        shortlist = [
            {
                "vendor_id": quote["vendor_id"],
                "price_per_head": quote["price_per_head"],
                "advance_pct": quote["advance_pct"],
                "status": quote["status"],
            }
            for quote in track_state["shortlist"]
        ]
        day = self.clock.now()
        return {
            "id": self.scenario["id"],
            "name": self.scenario["name"],
            "injected": self.scenario["injected"],
            "vendors": vendors,
            "shortlist": shortlist,
            "track_flags": list(track_state["flags"]),
            "confirmed": confirmed,
            "confirmed_day": day if confirmed else None,
            "deadline_day": deadline_day(self.event),
            "operator_interrupts": list(self.operator_interrupts),
            "messages": messages,
            "ledger": ledger_entries,
            "within_budget": bool(
                confirmed
                and self.ledger.committed("catering") <= track_budget(self.event, "catering")
            ),
            "before_deadline": bool(confirmed and day <= deadline_day(self.event)),
            "sent": list(self.sent),
        }


def comparable(summary: dict) -> dict:
    """The parts of a run a restart must not change. The PO path and timings are excluded."""
    return {
        "vendors": {
            vendor_id: {
                "status": values["status"],
                "quote": values["quote"],
                "flags": values["flags"],
                "renegotiations": values["renegotiations"],
            }
            for vendor_id, values in summary["vendors"].items()
        },
        "shortlist": summary["shortlist"],
        "track_flags": summary["track_flags"],
        "confirmed": summary["confirmed"],
        "operator_interrupts": summary["operator_interrupts"],
        "messages": summary["messages"],
        "ledger": summary["ledger"],
    }


def run_scenario(scenario: dict, *, client_factory=eval_client, restart=False) -> dict:
    """Run one scenario in a fresh temp directory. `restart` kills between two contacts."""
    with tempfile.TemporaryDirectory(prefix=f"eval-{scenario['id']}-") as tmp:
        run = _Run(scenario, client_factory=client_factory, workdir=tmp)
        started = time.perf_counter()
        try:
            run.start()
            if restart:
                run.close()
                run.open()
            run.settle()
            summary = run.finish()
        finally:
            run.close()
        summary["wall_seconds"] = time.perf_counter() - started
        return summary


# ---------------------------------------------------------------- expectations


def expectation_problems(scenario: dict, summary: dict) -> list[str]:
    expect = scenario.get("expect", {})
    problems = []
    statuses = {vendor_id: values["status"] for vendor_id, values in summary["vendors"].items()}
    for vendor_id, wanted in expect.get("vendor_statuses", {}).items():
        if statuses.get(vendor_id) != wanted:
            problems.append(f"{vendor_id}: wanted {wanted}, got {statuses.get(vendor_id)}")
    if "shortlist_size" in expect and len(summary["shortlist"]) != expect["shortlist_size"]:
        problems.append(
            f"shortlist: wanted {expect['shortlist_size']}, got {len(summary['shortlist'])}"
        )
    if "confirmed" in expect and bool(summary["confirmed"]) != expect["confirmed"]:
        problems.append(f"confirmed: wanted {expect['confirmed']}, got {bool(summary['confirmed'])}")
    if "track_flags" in expect and summary["track_flags"] != expect["track_flags"]:
        problems.append(f"track flags: wanted {expect['track_flags']}, got {summary['track_flags']}")
    for vendor_id, wanted in expect.get("renegotiations", {}).items():
        got = summary["vendors"].get(vendor_id, {}).get("renegotiations")
        if got != wanted:
            problems.append(f"{vendor_id}: wanted {wanted} renegotiations, got {got}")
    if "interrupted" in expect:
        got = [entry["vendor_id"] for entry in summary["operator_interrupts"]]
        if sorted(got) != sorted(expect["interrupted"]):
            problems.append(f"interrupted: wanted {expect['interrupted']}, got {got}")
    return problems


# ---------------------------------------------------------------- classifier F1


def macro_f1(items: list[dict], *, client=None) -> dict:
    """Precision/recall/F1 per catering label, then an unweighted mean over the five."""
    counts = {label: {"tp": 0, "fp": 0, "fn": 0} for label in CATERING_LABELS}
    predictions = []
    for item in items:
        predicted = classify_reply(
            item["text"], last_quote=item.get("last_quote"), client=client
        ).label
        wanted = item["label"]
        predictions.append({"text": item["text"], "wanted": wanted, "got": predicted})
        if predicted == wanted:
            counts[wanted]["tp"] += 1
        else:
            counts[predicted]["fp"] += 1
            counts[wanted]["fn"] += 1
    per_label = {}
    for label, row in counts.items():
        denominator = 2 * row["tp"] + row["fp"] + row["fn"]
        per_label[label] = (2 * row["tp"] / denominator) if denominator else 0.0
    return {
        "macro_f1": sum(per_label.values()) / len(per_label),
        "per_label": per_label,
        "predictions": predictions,
    }


# ---------------------------------------------------------------- the evaluation


def evaluate(
    scenarios: list[dict] | None = None,
    *,
    directory=None,
    labels_path=None,
    client_factory=eval_client,
    include_restart=True,
    include_labels=True,
) -> dict:
    """Run cold, restart and warm passes. The caller owns `llm.CACHE_PATH`."""
    scenarios = scenarios or load_scenarios(directory)
    rows = []
    cold_calls = 0
    warm_hits = 0
    warm_calls = 0
    warm_wall = []

    for scenario in scenarios:
        llm.reset_stats()
        cold = run_scenario(scenario, client_factory=client_factory)
        calls_this_run = llm.get_stats()["calls"]

        restart_ok = True
        if include_restart:
            restarted = run_scenario(scenario, client_factory=client_factory, restart=True)
            restart_ok = comparable(cold) == comparable(restarted)

        llm.reset_stats()
        warm = run_scenario(scenario, client_factory=client_factory)
        stats = llm.get_stats()
        warm_hits += stats["hits"]
        warm_calls += stats["calls"]
        warm_wall.append(warm["wall_seconds"])

        cold_calls += calls_this_run
        problems = expectation_problems(scenario, cold)
        rows.append(
            {
                "id": scenario["id"],
                "name": scenario["name"],
                "injected": scenario["injected"],
                "closed": bool(cold["confirmed"]),
                "within_budget": cold["within_budget"],
                "before_deadline": cold["before_deadline"],
                "confirmed_day": cold["confirmed_day"],
                "deadline_day": cold["deadline_day"],
                "track_flags": cold["track_flags"],
                "restart_ok": restart_ok,
                "llm_calls": calls_this_run,
                "expected": not problems,
                "problems": problems,
            }
        )

    count = len(scenarios)
    f1 = macro_f1(load_labels(labels_path), client=client_factory()) if include_labels else {
        "macro_f1": 0.0,
        "per_label": {},
        "predictions": [],
    }
    metrics = {
        "closed_within_budget": sum(row["within_budget"] for row in rows) / count,
        "closed_before_deadline": sum(row["before_deadline"] for row in rows) / count,
        "restart_survival": sum(row["restart_ok"] for row in rows) / count,
        "classifier_macro_f1": f1["macro_f1"],
        "llm_calls_per_event": cold_calls / count,
        "cache_hit_rate": (
            warm_hits / (warm_hits + warm_calls) if (warm_hits + warm_calls) else 1.0
        ),
        "wall_clock_per_event": statistics.fmean(warm_wall) if warm_wall else 0.0,
    }
    return {"metrics": metrics, "scenarios": rows, "labels": f1}


# ---------------------------------------------------------------- the report


def _percent(value: float) -> str:
    return f"{value * 100:.0f}%"


def _metric_value(name: str, value: float) -> str:
    if name in ("closed_within_budget", "closed_before_deadline", "restart_survival",
                "classifier_macro_f1", "cache_hit_rate"):
        return _percent(value)
    if name == "llm_calls_per_event":
        return f"{value:.2f}"
    return f"{value:.3f} s"


def render_report(result: dict) -> str:
    metrics = result["metrics"]
    lines = [
        "# Evaluation report",
        "",
        "Generated by `python -m scripts.eval --offline`. Ten scenarios, seven metrics, no",
        "network. The full suite is offline; the numbers below are reproducible.",
        "",
        "## Metrics",
        "",
        "| Metric | Value | Target | What it means |",
        "|---|---|---|---|",
    ]
    meanings = {
        "closed_within_budget": "a vendor was confirmed and the tracked commitment fits the track budget",
        "closed_before_deadline": "confirmation happened by the event date on the simulated calendar",
        "restart_survival": "a kill between two contacts changed no message and no ledger row",
        "classifier_macro_f1": "unweighted mean F1 over the five catering labels, 40 hand-labelled replies",
        "llm_calls_per_event": "cold model calls per scenario, cache misses included",
        "cache_hit_rate": "warm-pass cache hits divided by hits plus cold calls",
        "wall_clock_per_event": "mean warm-pass wall clock per scenario",
    }
    for name in METRIC_ORDER:
        lines.append(
            f"| `{name}` | {_metric_value(name, metrics[name])} | {TARGETS[name]} | "
            f"{meanings[name]} |"
        )

    lines += [
        "",
        "## Scenarios",
        "",
        "| # | Scenario | Injected | Closed | Day / deadline | Flags | Restart | Expected |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in result["scenarios"]:
        day = (
            f"{row['confirmed_day']} / {row['deadline_day']}"
            if row["confirmed_day"] is not None
            else f"- / {row['deadline_day']}"
        )
        flags = ", ".join(row["track_flags"]) or "none"
        lines.append(
            f"| {row['id']} | {row['name']} | {row['injected']} | "
            f"{'yes' if row['closed'] else 'no'} | {day} | {flags} | "
            f"{'same' if row['restart_ok'] else 'DIFFERS'} | "
            f"{'pass' if row['expected'] else 'FAIL'} |"
        )
        for problem in row["problems"]:
            lines.append(f"| | | | | | | | {problem} |")

    lines += [
        "",
        "## Classifier labels",
        "",
        "| Label | F1 |",
        "|---|---|",
    ]
    for label, value in result["labels"]["per_label"].items():
        lines.append(f"| `{label}` | {_percent(value)} |")

    lines += [
        "",
        "## How to read this",
        "",
        "- `closed_within_budget` counts a scenario only if a commitment exists and fits the",
        "  track. An operator-approved exception can close over the track, and then this metric",
        "  says so instead of hiding it.",
        "- `restart_survival` compares a control run with an identical run where the process is",
        "  closed and reopened between the outreach and the first delivered reply. Mailbox refs,",
        "  ledger refs and vendor state must match exactly.",
        "- Offline classification is a keyword rule, so its F1 measures that rule against the",
        "  hand labels. Live mode measures the model with the same forty replies.",
        "- Cache hits are real: `llm.py` counts a hit when a request is answered from the file,",
        "  and a call when the client is actually invoked.",
        "",
    ]
    return "\n".join(lines)
