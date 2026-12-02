"""Pull a structured quote out of a vendor reply with a forced tool call, then validate it."""
import re

from groq import BadRequestError
from pydantic import BaseModel, Field, ValidationError

from src import llm

MAX_ATTEMPTS = 3

SYSTEM_PROMPT = """You read a vendor's reply and record the quote it contains by calling record_quote.
Use only numbers that appear in the reply. The price is per head, in rupees.
If the reply gives no advance percentage, leave advance_pct out. Never calculate or guess."""


class Quote(BaseModel):
    price_per_head: int = Field(gt=0)
    advance_pct: int | None = Field(default=None, ge=0, le=100)
    notes: str = ""


# The tool the model is forced to call. Its arguments are the quote.
RECORD_QUOTE_TOOL = {
    "type": "function",
    "function": {
        "name": "record_quote",
        "description": "Record the quote a vendor gave in their reply.",
        "parameters": {
            "type": "object",
            "properties": {
                "price_per_head": {"type": "integer", "description": "Price per head in rupees"},
                "advance_pct": {"type": "integer", "description": "Advance demanded, in percent"},
                "notes": {"type": "string", "description": "A short phrase of anything else"},
            },
            "required": ["price_per_head"],
        },
    },
}


class ExtractionError(Exception):
    pass


def numbers_in(text: str) -> set[int]:
    """Every whole number written in the text. "Rs 1,200" gives 1200."""
    return {int(number.replace(",", "")) for number in re.findall(r"\d[\d,]*", text)}


def check_grounded(quote: Quote, reply_text: str) -> None:
    """The numbers must come from the reply itself, not from the model's imagination."""
    found = numbers_in(reply_text)
    if quote.price_per_head not in found:
        raise ValueError(f"price {quote.price_per_head} does not appear in the reply")
    if quote.advance_pct is not None and quote.advance_pct not in found:
        raise ValueError(f"advance {quote.advance_pct} does not appear in the reply")


def extract_quote(reply_text: str, *, seed=0, client=None) -> Quote:
    user = f"Vendor reply:\n{reply_text}"
    problem = ""
    for attempt in range(MAX_ATTEMPTS):
        prompt = user
        if problem:
            prompt += f"\n\nYour previous attempt was rejected: {problem}\nCall record_quote again."
        try:
            arguments = llm.call_tool(
                "extractor", SYSTEM_PROMPT, prompt, RECORD_QUOTE_TOOL,
                seed=f"{seed}-q{attempt}", client=client,
            )
            quote = Quote.model_validate_json(arguments)
            check_grounded(quote, reply_text)
            return quote
        except (ValidationError, ValueError, BadRequestError) as error:
            problem = " ".join(str(error).split())[:300]  # one line, kept short
    raise ExtractionError(f"no valid quote after {MAX_ATTEMPTS} attempts: {problem}")
