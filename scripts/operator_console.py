"""Operator console. Run from the project root.

  python -m scripts.operator_console run                   run vendor threads, then the shortlist
  python -m scripts.operator_console pending               show what is waiting for you
  python -m scripts.operator_console decide cat_03 reject  answer a rule break
  python -m scripts.operator_console decide catering approve
  python -m scripts.operator_console confirm cat_02        commit the money, write the purchase order
  python -m scripts.operator_console ledger                show the budget ledger
  python -m scripts.operator_console export                write the ledger to output/ledger.csv

Add --offline to skip Groq (a keyword rule classifies instead of the model).
Each command is a separate process. The paused threads live in the SQLite file.
"""
import argparse
import sys
from pathlib import Path

from src import llm
from src.confirm import confirm_vendor
from src.event_spec import load_event, track_budget
from src.graph import build_graph
from src.ledger import Ledger, LedgerError
from src.offline_client import offline_client
from src.persistence import DB_PATH, open_checkpointer
from src.personas import personas_for
from src.runner import (
    collect_quotes,
    decide,
    pending_payload,
    run_event,
    run_or_resume,
    thread_config,
    track_thread_config,
)
from src.track_graph import build_track_graph, new_track

sys.stdout.reconfigure(encoding="utf-8")

TRACK = "catering"
PROJECT_ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("command", choices=["run", "pending", "decide", "confirm", "ledger", "export"])
parser.add_argument("target", nargs="?", help="a vendor id or the track name")
parser.add_argument("decision", nargs="?", help="accept or reject (vendors); approve or reject (track)")
parser.add_argument("--db", default=DB_PATH)
parser.add_argument("--out", default="output", help="folder for purchase orders and the ledger export")
parser.add_argument("--offline", action="store_true")
args = parser.parse_args()

if args.offline:
    # Keep fake offline labels out of the real reply cache.
    llm.CACHE_PATH = Path(args.db).with_suffix(".llm_cache.json")

event = load_event(str(PROJECT_ROOT / "spec" / "event.json"))
event_name = event["name"]
saver = open_checkpointer(args.db)
vendor_graph = build_graph(
    client=offline_client() if args.offline else None,
    checkpointer=saver,
    event=event,
    track=TRACK,
)
track_graph = build_track_graph(checkpointer=saver)
vendor_ids = [p.vendor_id for p in personas_for(TRACK)]
track_config = track_thread_config(event_name, TRACK)


def show_pending():
    for vendor_id in vendor_ids:
        payload = pending_payload(vendor_graph, thread_config(event_name, vendor_id))
        if payload:
            quote = payload["quote"]
            print(
                f"PENDING {vendor_id}: {', '.join(payload['flags'])} | "
                f"Rs {quote['price_per_head']} per head, advance {quote['advance_pct']} | "
                f"decide: {' or '.join(payload['options'])}"
            )
    payload = pending_payload(track_graph, track_config)
    if payload:
        ranked = ", ".join(
            f"{q['vendor_id']} (Rs {q['price_per_head']})" for q in payload["shortlist"]
        )
        print(
            f"PENDING {TRACK}: {payload['kind']} | shortlist: {ranked or 'none'} | "
            f"decide: {' or '.join(payload['options'])}"
        )


if args.command == "run":
    for vendor_id, (how, state) in run_event(vendor_graph, event_name, vendor_ids).items():
        print(f"VENDOR {vendor_id} {state['status']} ({how})")
    waiting = [
        v for v in vendor_ids if pending_payload(vendor_graph, thread_config(event_name, v))
    ]
    if waiting:
        print(f"The {TRACK} shortlist waits until every vendor thread is settled.")
    else:
        quotes = collect_quotes(vendor_graph, event_name, vendor_ids)
        how, state = run_or_resume(track_graph, track_config, new_track(event_name, TRACK, quotes))
        print(f"TRACK {TRACK} {state['status']} ({how})")
    show_pending()

elif args.command == "pending":
    show_pending()

elif args.command == "decide":
    if args.target in vendor_ids:
        graph, config, decision = vendor_graph, thread_config(event_name, args.target), args.decision
    elif args.target == TRACK:
        graph, config, decision = track_graph, track_config, args.decision
    else:
        sys.exit(f"ERROR: unknown target {args.target!r}")
    try:
        state = decide(graph, config, {"decision": decision})
    except ValueError as error:
        sys.exit(f"ERROR: {error}")
    print(f"DECIDED {args.target}: status is now {state['status']}")

else:  # confirm, ledger or export: these use the money ledger
    ledger = Ledger(args.db)
    ledger.ensure_funds(event)

    def show_ledger():
        print(
            f"LEDGER funds Rs {event['budget_inr']} | committed Rs {ledger.committed()} | "
            f"balance Rs {ledger.balance()} | tentative Rs {ledger.tentative()}"
        )
        for track_name in event["budget_shares"]:
            budget = track_budget(event, track_name)
            print(
                f"TRACK {track_name}: committed Rs {ledger.committed(track_name)} of Rs {budget} "
                f"(left Rs {ledger.remaining_in_track(event, track_name)})"
            )
        for entry in ledger.entries():
            print(f"  #{entry['id']} {entry['kind']} Rs {entry['amount']} {entry['track']} {entry['note']}".rstrip())

    if args.command == "ledger":
        show_ledger()
    elif args.command == "export":
        final = ledger.export_csv(str(Path(args.out) / "ledger.csv"))
        print(f"EXPORTED {Path(args.out) / 'ledger.csv'} (final balance Rs {final})")
    else:  # confirm
        values = track_graph.get_state(track_config).values
        if not values or values["status"] != "approved":
            sys.exit(f"ERROR: the {TRACK} shortlist is not approved yet")
        chosen = [q for q in values["shortlist"] if q["vendor_id"] == args.target]
        if not chosen:
            sys.exit(f"ERROR: {args.target!r} is not on the approved {TRACK} shortlist")
        try:
            path, po = confirm_vendor(event, TRACK, chosen[0], ledger, args.out)
        except LedgerError as error:
            sys.exit(f"ERROR: {error}")
        print(f"CONFIRMED {args.target}: Rs {po['total']} committed, purchase order {path}")
        show_ledger()
