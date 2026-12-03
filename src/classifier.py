"""Classify a counterparty's reply into one of a fixed label set, with validated output.

Two label sets share one implementation. Catering is the default, so every Part 1 test and
the vendor graph keep their old contract. Sponsorship passes `label_set="sponsorship"`.
The model never gets to invent a label: membership is checked here, in code.
"""
from typing import Literal

from pydantic import BaseModel, ValidationError

from src import llm

CateringLabel = Literal[
    "quote_received", "detail_missing", "price_moved", "declined", "no_response"
]
SponsorshipLabel = Literal["interested", "wants_details", "counter", "declined", "no_response"]
Label = CateringLabel

CATERING_LABELS = (
    "quote_received", "detail_missing", "price_moved", "declined", "no_response",
)
SPONSORSHIP_LABELS = ("interested", "wants_details", "counter", "declined", "no_response")
LABEL_SETS = {"catering": CATERING_LABELS, "sponsorship": SPONSORSHIP_LABELS}

MAX_ATTEMPTS = 2

CATERING_PROMPT = """You classify a vendor's reply to an event organiser's enquiry.
Return JSON only, in exactly this shape: {"label": "<label>", "reason": "<one short sentence>"}

Labels:
- quote_received: the reply gives a concrete price for the service.
- detail_missing: the reply is on topic but has no concrete price, or asks the organiser for details before it can quote.
- price_moved: the reply gives a price different from the earlier quote shown to you. Use only when an earlier quote is shown.
- declined: the vendor cannot or will not do the event.
- no_response: the reply is empty or has no real content."""

SPONSORSHIP_PROMPT = """You classify a cafe's reply to a student event team's sponsorship pitch.
Return JSON only, in exactly this shape: {"label": "<label>", "reason": "<one short sentence>"}

Labels:
- interested: the cafe agrees to sponsor and gives a concrete amount.
- wants_details: the cafe asks for the audience, a deck, a package, or more information before deciding.
- counter: the cafe gives a sponsorship amount different from the earlier amount shown to you. Use only when an earlier amount is shown.
- declined: the cafe will not sponsor.
- no_response: the reply is empty or has no real content."""

SYSTEM_PROMPTS = {"catering": CATERING_PROMPT, "sponsorship": SPONSORSHIP_PROMPT}


class Classification(BaseModel):
    label: str
    reason: str


def classify_reply(
    reply_text: str,
    *,
    last_quote=None,
    seed=0,
    client=None,
    label_set: str = "catering",
) -> Classification:
    if label_set not in LABEL_SETS:
        raise ValueError(f"unknown label_set {label_set!r}; use catering or sponsorship")
    labels = LABEL_SETS[label_set]

    # Rule first: an empty reply needs no LLM call.
    if not reply_text.strip():
        return Classification(label="no_response", reason="empty reply")

    user = f"Reply:\n{reply_text}"
    if last_quote is not None:
        if label_set == "sponsorship":
            user += f"\n\nEarlier amount from this cafe: Rs {last_quote}."
        else:
            user += f"\n\nEarlier quote from this vendor: Rs {last_quote} per head."

    error_note = ""
    for attempt in range(MAX_ATTEMPTS):
        # A new seed per attempt, so a retry is not answered from the cache.
        text = llm.chat(
            "classifier", SYSTEM_PROMPTS[label_set], user + error_note,
            schema=Classification.model_json_schema(),
            seed=f"{label_set}:{seed}-try{attempt}", client=client,
        )
        try:
            result = Classification.model_validate_json(text)
        except ValidationError as exc:
            # Tell the model exactly what was wrong, or the retry repeats the mistake.
            error_note = (
                f"\n\nYour previous answer was invalid: {exc.errors()[0]['msg']}. "
                "Return JSON only, in the required shape."
            )
            continue
        if result.label not in labels:
            error_note = (
                f"\n\nYour previous answer used {result.label!r}. "
                f"Use exactly one of: {', '.join(labels)}."
            )
            continue
        # A changed price with no earlier quote is a first quote, whatever the model calls it.
        if label_set == "catering" and result.label == "price_moved" and last_quote is None:
            return Classification(label="quote_received", reason=result.reason)
        if label_set == "sponsorship" and result.label == "counter" and last_quote is None:
            return Classification(label="interested", reason=result.reason)
        return result
    raise ValueError("classifier gave no valid answer")
