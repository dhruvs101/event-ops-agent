"""Part 9 smoke test: draft, negotiate, and remember a ruling. Run from the project root.

  python -m scripts.negotiation_demo --offline --fresh
  python -m scripts.negotiation_demo --live --fresh

Offline uses scripted model turns: no API key, no network. Live makes a handful of real
Groq calls and prints what the model actually chose.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from src import llm
from src.draft import draft_outreach
from src.event_spec import load_event
from src.extractor import extract_quote
from src.negotiator import negotiate
from src.persistence import open_store
from src.rules import quote_flags
from src.rulings import load, record
from src.vendor_profile import PROFILES, VendorProfile
from src.vendor_service import LLMVendor

sys.stdout.reconfigure(encoding="utf-8")

parser = argparse.ArgumentParser()
parser.add_argument("--db", default="logs/negotiation.db")
parser.add_argument("--fresh", action="store_true", help="delete the database first")
parser.add_argument("--offline", action="store_true", help="scripted turns (the default)")
parser.add_argument("--live", action="store_true", help="use Groq instead of scripted turns")
args = parser.parse_args()
if args.live and args.offline:
    parser.error("choose --offline or --live, not both")

if args.fresh:
    Path(args.db).unlink(missing_ok=True)
if not args.live:
    # Keep fake offline answers out of the real reply cache.
    llm.CACHE_PATH = Path(args.db).with_suffix(".llm_cache.json")

EVENT = load_event("spec/event.json")
NAME = EVENT["name"]
CAP = (EVENT["budget_inr"] * EVENT["budget_shares"]["catering"]) // EVENT["people"]

print(f"EVENT {NAME} | {EVENT['people']} people | catering cap Rs {CAP:.0f}/head")
print()


# ---- a tiny scripted tool client, so offline mode shows the real graph ----

def call(name, arguments=None, call_id="c1"):
    return SimpleNamespace(
        id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(arguments or {}))
    )


def ai(*calls):
    return SimpleNamespace(content="", tool_calls=list(calls))


class ScriptedToolClient:
    def __init__(self, *messages):
        self.messages = list(messages)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        message = self.messages.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def show_decision(label, decision):
    if decision["action"] == "counter":
        detail = f"counter Rs {decision['price_per_head']}/head, advance {decision['advance_pct']}%"
        if decision.get("clamped"):
            detail += " (clamped by code)"
    elif decision["action"] == "accept":
        detail = "accept the quote"
    else:
        detail = f"escalate ({decision.get('reason', '')})"
    print(f"  {label:<34} -> {detail}")


# ================================================================ F5
print("F5  draft the first outreach")
if args.live:
    draft = draft_outreach(EVENT, PROFILES["cat_01"])
else:
    bad = json.dumps({"subject": "Catering quote", "body": "We would love a quote for 80 people."})
    good = json.dumps(
        {
            "subject": "Catering quote for GDG Campus Meetup",
            "body": (
                "Hello Spice Route Caterers,\n\nWe are organising GDG Campus Meetup for "
                "80 people on 2026-12-20. Could you send a quote for catering? We can work "
                "with an advance of up to 30%.\n\nThank you"
            ),
        }
    )
    # The first draft omits the date; the retry has it.
    class DraftClient:
        def __init__(self):
            self.calls = []
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **request):
            self.calls.append(request)
            text = bad if len(self.calls) == 1 else good
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=None))]
            )

    client = DraftClient()
    draft = draft_outreach(EVENT, PROFILES["cat_01"], client=client)
    print(f"  calls: {len(client.calls)} (the first draft missed the date)")
print(f"  source: {draft['source']}")
print(f"  subject: {draft['subject']}")
for line in draft["body"].splitlines():
    print(f"  | {line}")
print()


# ================================================================ F6
print("F6  negotiate inside the guardrails")
quote_330 = {"price_per_head": 330, "advance_pct": 30}
quote_260 = {"price_per_head": 260, "advance_pct": 20}

if args.live:
    profile = VendorProfile(
        "premium_01", "Premium Caterers", "catering", "stubborn", 330, 300, 20, 4, 1
    )
    vendor = LLMVendor(profiles={"premium_01": profile})
    conversation = [
        {"role": "agent", "kind": "outreach", "round": 1, "body": "Can you quote for 80 people?"}
    ]
    reply = vendor.reply("premium_01", conversation)
    print(f"  vendor says: {reply!r}")
    try:
        extracted = extract_quote(reply).model_dump()
    except Exception as error:  # a live reply can be prose; keep the demo honest
        print(f"  could not extract a quote ({error}); using the profile's list price")
        extracted = dict(quote_330)
    decision = negotiate(
        event=EVENT, track="catering", vendor_id="premium_01",
        quote=extracted, history=[extracted],
    )
    show_decision(f"quote Rs {extracted['price_per_head']}", decision)
else:
    first = ScriptedToolClient(
        ai(call("budget_headroom", {"track": "catering"})),
        ai(call("propose_counter", {"price_per_head": 330, "advance_pct": 30})),
    )
    show_decision(
        "over cap, one counter left",
        negotiate(event=EVENT, track="catering", vendor_id="cat_01",
                  quote=quote_330, history=[quote_330], client=first),
    )

    second = ScriptedToolClient(
        ai(call("propose_counter", {"price_per_head": 330, "advance_pct": 30})),
        ai(call("escalate", {"reason": "vendor held at 330"})),
    )
    show_decision(
        "vendor holds, no counter left",
        negotiate(event=EVENT, track="catering", vendor_id="cat_01",
                  quote=quote_330, history=[quote_330, quote_330],
                  counters_used=1, client=second),
    )

    third = ScriptedToolClient(ai(call("accept_quote")))
    show_decision(
        "within cap",
        negotiate(event=EVENT, track="catering", vendor_id="cat_01",
                  quote=quote_260, history=[quote_260], client=third),
    )
print()


# ================================================================ F7
print("F7  an operator ruling is long-term memory")
store = open_store(args.db)
record(store, NAME, {"max_advance_pct": 40})
stored = load(store, NAME)
print(f"  stored for {NAME!r}: {stored}")

for advance in (35, 45):
    flags = quote_flags({"price_per_head": 250, "advance_pct": advance}, EVENT, "catering", stored)
    print(f"  a {advance}% advance is flagged: {flags or 'no'}")
print(f"  another event sees: {load(store, 'Some Other Event')}")

store.conn.close()
print("\nDone.")
