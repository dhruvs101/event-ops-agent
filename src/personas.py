"""Simulated vendors: who they are and how they behave."""
from dataclasses import dataclass

TEMPERAMENTS = {"friendly", "slow", "vague", "pushy_advance", "flaky"}
SCRIPTED = {"flaky"}  # scripted with canned replies, no LLM call (saves free-tier quota)


@dataclass(frozen=True)
class Persona:
    vendor_id: str
    name: str
    track: str
    temperament: str
    price_per_head: int       # rupees
    advance_pct: int          # percent advance the vendor asks for
    reply_after_rounds: int   # rounds of silence before the vendor replies

    def __post_init__(self):
        if self.temperament not in TEMPERAMENTS:
            raise ValueError(f"unknown temperament: {self.temperament}")

    @property
    def uses_llm(self) -> bool:
        return self.temperament not in SCRIPTED


PERSONAS = [
    Persona("cat_01", "Spice Route Caterers", "catering", "friendly", 260, 20, 0),
    Persona("cat_02", "Annapurna Kitchen", "catering", "slow", 240, 25, 2),
    Persona("cat_03", "Sharma & Sons Catering", "catering", "vague", 290, 30, 1),
    Persona("cat_04", "QuickBite Events", "catering", "pushy_advance", 250, 60, 0),
    Persona("cat_05", "Flavours of Jaipur", "catering", "flaky", 230, 20, 0),
]


def personas_for(track: str) -> list[Persona]:
    return [p for p in PERSONAS if p.track == track]
