"""What the agent knows about a vendor, and the limit the vendor never reveals.

The profile is the counterparty's private configuration. `list_price` is what the
vendor opens at; `floor_price` is the lowest number it will ever say. The model that
plays the vendor sees the floor in its prompt, but the agent's rules never do: a
negotiation is only interesting if one side cannot see the other's limit.
"""
from dataclasses import dataclass

from src.personas import PERSONAS, Persona

TEMPERAMENTS = {"friendly", "slow", "vague", "pushy_advance", "flaky", "stubborn"}
SCRIPTED_TEMPERAMENTS = {"flaky", "slow"}  # canned replies: deterministic and quota-free
FLOOR_GAP = 20  # rupees below the opening price that a vendor will still accept


@dataclass(frozen=True)
class VendorProfile:
    vendor_id: str
    name: str
    track: str
    temperament: str          # friendly | slow | vague | pushy_advance | flaky | stubborn
    list_price: int           # what they open at, rupees per head
    floor_price: int          # never revealed, never goes below
    advance_pct: int
    max_rounds: int           # patience: after this many agent turns, they stop replying
    reply_after_days: int     # simulated days between our message and their reply

    def __post_init__(self):
        if self.temperament not in TEMPERAMENTS:
            raise ValueError(f"unknown temperament: {self.temperament}")
        if self.list_price <= 0 or self.floor_price <= 0:
            raise ValueError("prices must be positive")
        if self.floor_price > self.list_price:
            raise ValueError("floor_price cannot be above list_price")
        if self.max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")
        if self.reply_after_days < 0:
            raise ValueError("reply_after_days cannot be negative")

    @property
    def uses_llm(self) -> bool:
        return self.temperament not in SCRIPTED_TEMPERAMENTS


def profile_from_persona(persona: Persona) -> VendorProfile:
    return VendorProfile(
        vendor_id=persona.vendor_id,
        name=persona.name,
        track=persona.track,
        temperament=persona.temperament,
        list_price=persona.price_per_head,
        floor_price=persona.price_per_head - FLOOR_GAP,
        advance_pct=persona.advance_pct,
        max_rounds=4,
        reply_after_days=persona.reply_after_rounds,
    )


PROFILES = {persona.vendor_id: profile_from_persona(persona) for persona in PERSONAS}
