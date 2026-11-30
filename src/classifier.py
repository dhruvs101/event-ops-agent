"""Classify a vendor's reply into one of five labels, with validated structured output."""
from typing import Literal

from pydantic import BaseModel, ValidationError

from src import llm

Label = Literal["quote_received", "detail_missing", "price_moved", "declined", "no_response"]
MAX_ATTEMPTS = 2

SYSTEM_PROMPT = """You classify a vendor's reply to an event organiser's enquiry.
Return JSON only, in exactly this shape: {"label": "<label>", "reason": "<one short sentence>"}

Labels:
- quote_received: the reply gives a concrete price for the service.
- detail_missing: the reply is on topic but has no concrete price, or asks the organiser for details before it can quote.
- price_moved: the reply gives a price different from the earlier quote shown to you. Use only when an earlier quote is shown.
- declined: the vendor cannot or will not do the event.
- no_response: the reply is empty or has no real content."""


class Classification(BaseModel):
    label: Label
    reason: str


def classify_reply(reply_text: str, *, last_quote=None, seed=0, client=None) -> Classification:
    # Rule first: an empty reply needs no LLM call.
    if not reply_text.strip():
        return Classification(label="no_response", reason="empty reply")

    user = f"Vendor reply:\n{reply_text}"
    if last_quote is not None:
        user += f"\n\nEarlier quote from this vendor: Rs {last_quote} per head."

    error_note = ""
    for attempt in range(MAX_ATTEMPTS):
        # A new seed per attempt, so a retry is not answered from the cache.
        text = llm.chat(
            "classifier", SYSTEM_PROMPT, user + error_note,
            schema=Classification.model_json_schema(),
            seed=f"{seed}-try{attempt}", client=client,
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
        # A price with no earlier quote is a first quote, whatever the model calls it.
        if result.label == "price_moved" and last_quote is None:
            return Classification(label="quote_received", reason=result.reason)
        return result
    raise ValueError("classifier gave no valid answer")
