"""A fake Groq client for offline runs and tests: simple keyword and regex rules."""
import json
import re
from types import SimpleNamespace


def tool_arguments_from_prompt(request: dict) -> str:
    """Stand-in for the model's tool call: read the price and advance with regexes."""
    reply = request["messages"][1]["content"]
    arguments = {}
    price = re.search(r"Rs\s*(\d[\d,]*)", reply)
    if price:
        arguments["price_per_head"] = int(price.group(1).replace(",", ""))
    advance = re.search(r"(\d+)%\s*advance", reply)
    if advance:
        arguments["advance_pct"] = int(advance.group(1))
    return json.dumps(arguments)


def offline_client():
    def create(**request):
        if "tools" in request:
            call = SimpleNamespace(function=SimpleNamespace(arguments=tool_arguments_from_prompt(request)))
            message = SimpleNamespace(content=None, tool_calls=[call])
        else:
            reply = request["messages"][1]["content"]
            label = "quote_received" if "per head" in reply else "detail_missing"
            content = json.dumps({"label": label, "reason": "offline keyword rule"})
            message = SimpleNamespace(content=content, tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
