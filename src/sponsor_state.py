"""The state that flows through one sponsorship thread's graph."""
from typing import TypedDict


class SponsorState(TypedDict):
    cafe_id: str
    reply_text: str          # the cafe's latest reply ("" means silence)
    round_no: int            # how many times we have contacted this cafe
    label: str               # interested, wants_details, counter, declined, no_response
    reason: str              # the classifier's one-line reason
    action: str              # the last branch the thread was routed to
    ask_inr: int             # what we asked for
    offer_inr: int | None    # the cafe's latest amount, if it gave one
    committed_inr: int       # confirmed income, 0 until the agreement is written
    package: str             # what the sponsor receives
    flags: list[str]         # rules the offer breaks, e.g. below_minimum
    status: str              # open, needs_negotiation, needs_approval, confirmed,
                             # declined, tentative or dropped
    renegotiations: int      # counter offers sent so far
    details_sent: int        # package/details replies sent so far
    chase_count: int         # chases sent so far
    counter: dict | None     # the last counter we sent
    conversation: list[dict] # the messages exchanged
    log: list[str]           # decision log, one entry per step


def new_sponsor(cafe_id: str, ask_inr: int, package: str) -> SponsorState:
    return {
        "cafe_id": cafe_id,
        "reply_text": "",
        "round_no": 0,
        "label": "",
        "reason": "",
        "action": "",
        "ask_inr": ask_inr,
        "offer_inr": None,
        "committed_inr": 0,
        "package": package,
        "flags": [],
        "status": "open",
        "renegotiations": 0,
        "details_sent": 0,
        "chase_count": 0,
        "counter": None,
        "conversation": [],
        "log": [],
    }
