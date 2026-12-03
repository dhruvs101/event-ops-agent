"""The counterparty seam: a vendor that answers in character, outside the graph.

`VendorService` is a protocol, not a base class, so a real vendor API can replace the
simulation without touching the graph. Two implementations:

- LLMVendor plays the profile with one structured model call per reply, then checks the
  hidden floor in code. The model does not enforce its own limit.
- ScriptedVendor reuses the canned replies for flaky and slow personas, which keeps the
  free tier safe and the tests deterministic.
"""
import json
import re
from typing import Protocol

from src import llm
from src.mock_vendor import get_reply
from src.vendor_profile import PROFILES, VendorProfile

REPLY_SCHEMA = {
    "type": "object",
    "properties": {"reply": {"type": "string"}},
    "required": ["reply"],
    "additionalProperties": False,
}

PRICE_RE = re.compile(r"Rs\s*(\d[\d,]*)")


class VendorService(Protocol):
    def send(self, vendor_id: str, kind: str, body: str) -> None: ...
    def reply(self, vendor_id: str, conversation: list[dict]) -> str: ...


def _parse_reply(text: str) -> str:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"vendor reply was not JSON: {text!r}") from error
    reply = data.get("reply") if isinstance(data, dict) else None
    if not isinstance(reply, str):
        raise ValueError(f"vendor reply is missing the reply field: {text!r}")
    return reply.strip()


def prices_in(text: str) -> list[int]:
    """Every rupee amount in the text. Used to police the hidden floor."""
    return [int(number.replace(",", "")) for number in PRICE_RE.findall(text)]


def clamp_to_floor(text: str, floor_price: int) -> str:
    """Replace any price below the floor. The last line of defence, not the first."""
    def replace(match):
        value = int(match.group(1).replace(",", ""))
        return f"Rs {floor_price}" if value < floor_price else match.group(0)

    return PRICE_RE.sub(replace, text)


class LLMVendor:
    """A vendor played by the persona model. One reply per call, no hidden state."""

    def __init__(self, profiles: dict[str, VendorProfile] | None = None, client=None):
        self.profiles = profiles or PROFILES
        self.client = client

    def send(self, vendor_id: str, kind: str, body: str) -> None:
        if vendor_id not in self.profiles:
            raise KeyError(f"unknown vendor {vendor_id!r}")

    def reply(self, vendor_id: str, conversation: list[dict]) -> str:
        profile = self.profiles[vendor_id]
        rounds = sum(1 for message in conversation if message.get("role") == "agent")
        if rounds > profile.max_rounds:
            return ""  # patience is gone: silence, not an error

        system = self._system_prompt(profile)
        user = self._user_prompt(conversation)
        text = llm.chat(
            "persona", system, user, schema=REPLY_SCHEMA, client=self.client
        )
        reply = _parse_reply(text)

        if any(price < profile.floor_price for price in prices_in(reply)):
            # One retry with the mistake named, then clamp. Never let the floor leak.
            feedback = (
                f"{user}\n\nYour last reply quoted below Rs {profile.floor_price}. "
                f"Rewrite it at Rs {profile.floor_price} or above, without mentioning a floor."
            )
            text = llm.chat(
                "persona", system, feedback, schema=REPLY_SCHEMA, seed=1, client=self.client
            )
            reply = _parse_reply(text)
        return clamp_to_floor(reply, profile.floor_price)

    @staticmethod
    def _system_prompt(profile: VendorProfile) -> str:
        return (
            f"You are {profile.name}, a {profile.temperament} {profile.track} vendor. "
            f"Your opening price is Rs {profile.list_price} per head. "
            f"Your absolute floor is Rs {profile.floor_price} per head; never quote or imply "
            f"a number below it, and never mention that a floor exists. "
            f"You ask for {profile.advance_pct}% advance. "
            f"Reply in one or two short sentences. After {profile.max_rounds} exchanges you "
            f"stop replying."
        )

    @staticmethod
    def _user_prompt(conversation: list[dict]) -> str:
        if not conversation:
            return "No messages yet. Write your opening reply."
        lines = []
        for message in conversation:
            if message.get("role") == "agent":
                kind = message.get("kind", "outreach")
                round_no = message.get("round", "?")
                lines.append(f"Organiser ({kind}, round {round_no}): {message.get('body', '')}")
            else:
                lines.append(f"You: {message.get('body', '')}")
        return "Conversation so far:\n" + "\n".join(lines) + "\n\nWrite your next reply."


class ScriptedVendor:
    """The canned vendors, behind the same protocol. No model call, no quota."""

    def send(self, vendor_id: str, kind: str, body: str) -> None:
        pass

    def reply(self, vendor_id: str, conversation: list[dict]) -> str:
        agent_turns = [m for m in conversation if m.get("role") == "agent"]
        if not agent_turns:
            return ""
        last = agent_turns[-1]
        return get_reply(
            vendor_id,
            last.get("kind", "outreach"),
            int(last.get("round", len(agent_turns))),
        )


class RoutedVendor:
    """Pick the scripted path for flaky/slow, the model for everyone else."""

    def __init__(self, profiles: dict[str, VendorProfile] | None = None, client=None):
        self.profiles = profiles or PROFILES
        self.llm_vendor = LLMVendor(profiles=self.profiles, client=client)
        self.scripted_vendor = ScriptedVendor()

    def send(self, vendor_id: str, kind: str, body: str) -> None:
        self.llm_vendor.send(vendor_id, kind, body)

    def reply(self, vendor_id: str, conversation: list[dict]) -> str:
        profile = self.profiles[vendor_id]
        if profile.uses_llm:
            return self.llm_vendor.reply(vendor_id, conversation)
        return self.scripted_vendor.reply(vendor_id, conversation)
