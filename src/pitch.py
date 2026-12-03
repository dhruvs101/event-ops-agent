"""Draft a sponsorship pitch, then check it against the facts.

This is the sponsorship analogue of `draft.py`: the model writes, the code checks. A pitch
that does not name the cafe or the audience size is not useful, so it is sent back once
with the missing fact named. If the second draft still misses a fact, the template wins.
"""
import json

from src import llm

MAX_ATTEMPTS = 2

PITCH_SCHEMA = {
    "type": "object",
    "properties": {
        "subject": {"type": "string"},
        "body": {"type": "string"},
    },
    "required": ["subject", "body"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You write a short sponsorship pitch from a student event team to a cafe.
Return JSON only: {"subject": "...", "body": "..."}.
Rules:
- Name the cafe and the event.
- State the audience size and the kind of audience.
- Offer one concrete benefit, such as a logo on posters, a stall, or a social media mention.
- Two short paragraphs at most. No invented prices or promises."""


def template(event: dict, cafe: dict) -> dict:
    """The deterministic fallback. It always names the cafe and the audience size."""
    benefit = event.get(
        "sponsorship_package",
        "a logo on the event posters and a social media mention",
    )
    return {
        "subject": f"{cafe['name']}: sponsor {event['name']}",
        "body": (
            f"Hello {cafe['name']},\n\n"
            f"We are organising {event['name']} for {event['people']} students on "
            f"{event['date']}. We would like to talk about sponsorship.\n\n"
            f"In return we can offer {benefit}.\n\nThank you"
        ),
        "source": "template",
    }


def missing_facts(body: str, event: dict, cafe: dict) -> list[str]:
    """The facts a useful pitch must state. Returned as readable names for the retry."""
    missing = []
    if cafe["name"] not in body:
        missing.append(f"the cafe name ({cafe['name']})")
    if str(event["people"]) not in body:
        missing.append(f"the audience size ({event['people']})")
    return missing


def draft_pitch(event: dict, cafe: dict, *, client=None, seed=0) -> dict:
    """Return {"subject", "body", "source"}; source is "llm" or "template"."""
    interests = ", ".join(event.get("audience_interests", [])) or "students"
    benefit = event.get(
        "sponsorship_package",
        "a logo on the event posters and a social media mention",
    )
    user = (
        f"Event: {event['name']}\n"
        f"Date: {event['date']}\n"
        f"Audience: {event['people']} students interested in {interests}\n"
        f"Cafe: {cafe['name']} ({cafe['area']} area)\n"
        f"What we can offer: {benefit}\n\n"
        "Write the first sponsorship pitch."
    )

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
            schema=PITCH_SCHEMA,
            seed=f"pitch:{event['name']}:{cafe['cafe_id']}:{seed}-{attempt}",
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
        missing = missing_facts(body, event, cafe)
        if not missing:
            return {"subject": subject.strip(), "body": body.strip(), "source": "llm"}

    return template(event, cafe)
