"""Kill-and-restart demo. Run from the project root.

  python -m scripts.crash_demo --fresh --crash-after 4    dies in the middle of the event
  python -m scripts.crash_demo                            restart: resumes where it stopped

Add --offline to skip Groq and use a keyword rule for classification instead.
"""
import argparse
import os
import sys
from pathlib import Path

from src import llm
from src.graph import build_graph
from src.mock_vendor import get_reply
from src.offline_client import offline_client
from src.persistence import DB_PATH, open_checkpointer
from src.personas import personas_for
from src.runner import run_event

sys.stdout.reconfigure(encoding="utf-8")

parser = argparse.ArgumentParser()
parser.add_argument("--db", default=DB_PATH)
parser.add_argument("--crash-after", type=int, default=0, help="kill the process at this contact")
parser.add_argument("--fresh", action="store_true", help="delete the database first")
parser.add_argument("--offline", action="store_true", help="no Groq calls")
args = parser.parse_args()

if args.fresh:
    Path(args.db).unlink(missing_ok=True)
if args.offline:
    # Keep fake offline labels out of the real reply cache.
    llm.CACHE_PATH = Path(args.db).with_suffix(".llm_cache.json")

contacts = 0


def vendor(vendor_id, kind, round_no):
    global contacts
    contacts += 1
    print(f"contact {contacts}: {vendor_id} {kind}", flush=True)
    if args.crash_after and contacts == args.crash_after:
        print(">>> crashing now", flush=True)
        os._exit(1)  # no cleanup, like a killed process
    return get_reply(vendor_id, kind, round_no)


graph = build_graph(
    client=offline_client() if args.offline else None,
    vendor=vendor,
    checkpointer=open_checkpointer(args.db),
)
vendor_ids = [p.vendor_id for p in personas_for("catering")]

for vendor_id, (how, state) in run_event(graph, "GDG Campus Meetup", vendor_ids).items():
    print(f"RESULT {vendor_id} {state['status']} ({how})")
