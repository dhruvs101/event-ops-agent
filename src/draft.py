"""Draft the first outreach email, then check it against the event's facts.

The model writes; the code checks. A draft that does not name the date and the headcount
is not useful to a vendor, so it is sent back once with the missing fact named. If the
second draft still misses a fact, the template wins: a boring correct email beats a
fluent wrong one.
"""
import json

from src import llm
from src.vendor_profile import VendorProfile

MAX_ATTEMPTS = 2

OUTREACH_SCHEMA = {
    "type": "object",
    "properties": {
        "subject": {"type": "string"},
        "body": {"type": "string"},
    },
    "required": ["subject", "body"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You write the first outreach email from an event organiser to a vendor.
Return JSON only: {"subject": "...", "body": "..."}.
Rules:
- Name the event, the date and the headcount in the body.
- Say which service you need from this vendor.
- If an advance limit is given, state it as something we can offer, not as a guarantee.
- Two short paragraphs at most. No invented prices, menus or promises."""


def template(event: dict, profile: VendorProfile, max_advance_pct: int | None) -> dict:
    """The deterministic fallback. It always contains the date and the headcount."""
    advance = (
        f" We can work with an advance of up to {max_advance_pct}%."
        if max_advance_pct is not None
        else ""
    )
    return {
        "subject": f"{profile.name}: quote for {event['name']}",
        "body": (
            f"Hello {profile.name},\n\n"
            f"We are organising {event['name']} for {event['people']} people on "
            f"{event['date']}. Could you send a quote for {profile.track}?{advance}\n\n"
            "Thank you"
        ),
        "source": "template",
    }


def missing_facts(body: str, event: dict) -> list[str]:
    """The facts a useful outreach must state. Returned as readable names for the retry."""
    missing = []
    if event["date"] not in body:
        missing.append(f"the date ({event['date']})")
    if str(event["people"]) not in body:
        missing.append(f"the headcount ({event['people']})")
    return missing


def draft_outreach(
    event: dict,
    profile: VendorProfile,
    *,
    max_advance_pct: int | None = None,
    client=None,
    seed=0,
) -> dict:
    """Return {"subject", "body", "source"}; source is "llm" or "template"."""
    limit = max_advance_pct
    if limit is None:
        limit = event.get("standing_rulings", {}).get("max_advance_pct")

    facts = (
        f"Event: {event['name']}\n"
        f"Date: {event['date']}\n"
        f"Headcount: {event['people']}\n"
        f"Service needed: {profile.track}\n"
        f"Vendor: {profile.name}\n"
    )
    if limit is not None:
        facts += f"Advance we can offer: up to {limit}% (a request, not a promise).\n"
    user = facts + "\nWrite the first outreach email."

    missing: list[str] = []
    for attempt in range(MAX_ATTEMPTS):
        prompt = user
        if missing:
            prompt += (
                f"\n\nYour previous draft was missing {', '.join(missing)}. "
                "Include them exactly."
            )
        text = llm.chat(
            "drafter",
            SYSTEM_PROMPT,
            prompt,
            schema=OUTREACH_SCHEMA,
            # One cache entry per event, vendor and seed; the attempt keeps a retry fresh.
            seed=f"draft:{event['name']}:{profile.vendor_id}:{seed}-{attempt}",
            client=client,
        )
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            missing = ["valid JSON with a subject and a body"]
            continue
        subject = data.get("subject") if isinstance(data, dict) else None
        body = data.get("body") if isinstance(data, dict) else None
        if (
            not isinstance(subject, str)
            or not isinstance(body, str)
            or not subject.strip()
            or not body.strip()
        ):
            missing = ["a non-empty subject and body"]
            continue
        missing = missing_facts(body, event)
        if not missing:
            return {"subject": subject.strip(), "body": body.strip(), "source": "llm"}

    return template(event, profile, limit)
