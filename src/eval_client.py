"""The fake client the evaluation harness uses for `--offline`.

It is deliberately separate from `src/offline_client.py`. The console's offline client is a
rough keyword rule that only needs to keep demos moving; the evaluator needs a label for
every catering class, including silence and a moved price, so the ten scenarios can exercise
the real routers. Keeping them apart means tuning the evaluator cannot change a demo.
"""
import json
import re
from types import SimpleNamespace

from src.offline_client import tool_arguments_from_prompt

CATERING_LABELS = ("quote_received", "detail_missing", "price_moved", "declined", "no_response")
SPONSORSHIP_LABELS = ("interested", "wants_details", "counter", "declined", "no_response")

_DECLINED = (
    "cannot", "can't", "not able", "unable", "not interested", "no thanks",
    "decline", "won't", "will not",
)
_PRICE_MOVED = (
    "instead", "revised", "new price", "updated price", "raise", "raised",
    "now rs", "counter-offer", "counter offer",
)
_DETAILS = (
    "details", "menu", "depends", "will see", "let you know", "more information",
    "more info", "package",
)


def label_for(reply: str) -> str:
    """A deterministic catering label. Silence is a real answer: no_response."""
    text = (reply or "").strip().lower()
    if not text:
        return "no_response"
    if any(word in text for word in _DECLINED):
        return "declined"
    if any(word in text for word in _PRICE_MOVED):
        return "price_moved"
    # A price wins over a passing mention of the menu: "the vegetarian menu comes to Rs 245".
    if "per head" in text or re.search(r"rs\s*\d", text):
        return "quote_received"
    if any(word in text for word in _DETAILS):
        return "detail_missing"
    return "detail_missing"


def sponsorship_label_for(reply: str) -> str:
    text = (reply or "").strip().lower()
    if not text:
        return "no_response"
    if any(word in text for word in _DECLINED):
        return "declined"
    if any(word in text for word in _DETAILS):
        return "wants_details"
    if re.search(r"rs\s*\d", text):
        return "interested"
    return "no_response"


def eval_client():
    """A fake Groq client with the same shape as `offline_client()`."""

    def create(**request):
        if "tools" in request:
            call = SimpleNamespace(
                function=SimpleNamespace(arguments=tool_arguments_from_prompt(request))
            )
            message = SimpleNamespace(content=None, tool_calls=[call])
        else:
            system = request["messages"][0]["content"].lower()
            reply = request["messages"][1]["content"]
            if "write a short sponsorship pitch" in system:
                content = json.dumps({"subject": "Sponsorship pitch", "body": reply})
            elif "write the first outreach email" in system:
                content = json.dumps({"subject": "Quote request", "body": reply})
            elif "sponsorship" in system:
                content = json.dumps(
                    {"label": sponsorship_label_for(reply), "reason": "eval keyword rule"}
                )
            else:
                content = json.dumps(
                    {"label": label_for(reply), "reason": "eval keyword rule"}
                )
            message = SimpleNamespace(content=content, tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
