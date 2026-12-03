"""The waiting workflow, day by day. Run from the project root.

  python -m scripts.waiting_demo --offline --fresh
  python -m scripts.waiting_demo --days 12 --fresh
  python -m scripts.waiting_demo --rules --offline

Each vendor is contacted once, then parks. Every tick advances simulated time by one
day and resumes only the threads whose reply is due. Nothing sleeps and nothing polls.
"""
import argparse
import sys
from pathlib import Path

from src import llm
from src.clock import Clock
from src.event_spec import load_event
from src.graph import build_graph
from src.mailbox import Mailbox
from src.mock_vendor import get_reply
from src.offline_client import offline_client
from src.persistence import DB_PATH, open_checkpointer
from src.personas import personas_for
from src.runner import (
    pending_payload,
    start_waiting,
    thread_config,
    tick,
    waiting_payload,
)
from src.vendor_profile import PROFILES
from src.vendor_service import RoutedVendor

sys.stdout.reconfigure(encoding="utf-8")

parser = argparse.ArgumentParser()
parser.add_argument("--db", default=DB_PATH)
parser.add_argument("--days", type=int, default=20)
parser.add_argument("--fresh", action="store_true", help="delete the database first")
parser.add_argument("--offline", action="store_true", help="canned vendors and no Groq calls")
parser.add_argument("--rules", action="store_true", help="apply the event's budget and advance rules")
args = parser.parse_args()

if args.fresh:
    Path(args.db).unlink(missing_ok=True)
if args.offline:
    # Keep fake offline labels out of the real reply cache.
    llm.CACHE_PATH = Path(args.db).with_suffix(".llm_cache.json")

event = load_event("spec/event.json")
name = event["name"]
vendor_ids = [persona.vendor_id for persona in personas_for("catering")]

saver = open_checkpointer(args.db)
box = Mailbox(args.db)
clock = Clock(args.db)
graph = build_graph(
    client=offline_client() if args.offline else None,
    vendor=get_reply if args.offline else RoutedVendor(),
    checkpointer=saver,
    event=event if args.rules else None,
    track="catering",
    mailbox=box,
    clock=clock,
    event_name=name,
    delay_for=lambda vendor_id: PROFILES[vendor_id].reply_after_days,
)


def config_for(vendor_id):
    return thread_config(name, vendor_id)


def is_waiting(vendor_id):
    return waiting_payload(graph, config_for(vendor_id)) is not None


def is_pending(vendor_id):
    return pending_payload(graph, config_for(vendor_id)) is not None


print(f"EVENT {name} | day {clock.now()} | {len(vendor_ids)} vendors")
for vendor_id, (how, state) in start_waiting(graph, name, vendor_ids).items():
    print(f"  DAY {clock.now()} START  {vendor_id} {state['status']:<8} ({how})")

for _ in range(args.days):
    if not any(is_waiting(vendor_id) for vendor_id in vendor_ids):
        break
    now, resumed = tick(graph, name, vendor_ids, box, clock, days=1)
    for vendor_id, state in resumed.items():
        detail = state["action"] or state["status"]
        print(
            f"  DAY {now} RESUME {vendor_id} {state['status']:<8} "
            f"{detail} (label={state['label'] or '-'})"
        )
    for vendor_id in vendor_ids:
        if is_pending(vendor_id):
            payload = pending_payload(graph, config_for(vendor_id))
            print(f"  DAY {now} PENDING {vendor_id}: {', '.join(payload['flags'])} - operator needed")
    if any(is_pending(vendor_id) for vendor_id in vendor_ids):
        break

print(f"\nDAY {clock.now()} FINAL")
for vendor_id in vendor_ids:
    state = graph.get_state(config_for(vendor_id)).values
    quote = state.get("quote")
    price = f"Rs {quote['price_per_head']}" if quote else "-"
    print(f"  {vendor_id} {state['status']:<18} {price:<8} {state['log'][-1] if state['log'] else ''}")

saver.conn.close()
box.close()
clock.close()
