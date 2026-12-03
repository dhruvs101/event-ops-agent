"""The state that flows through one vendor thread's graph."""
from typing import TypedDict


class ThreadState(TypedDict):
    vendor_id: str
    reply_text: str          # the vendor's latest reply ("" means silence)
    last_quote: int | None   # earlier price per head from this vendor, if any
    round_no: int            # how many times we have contacted this vendor
    followup_count: int      # follow-ups sent so far
    chase_count: int         # chases sent so far
    label: str               # filled in by the classify node
    reason: str              # the classifier's one-line reason
    action: str              # the last branch the thread was routed to
    quote: dict | None       # the extracted quote, once there is one
    quotes: list[dict]       # every quote this vendor has given, oldest first
    flags: list[str]         # rules the quote breaks, e.g. over_budget
    status: str              # open, waiting, quoted, needs_review, needs_approval,
                             # approved_exception, needs_negotiation or dropped
    renegotiations: int      # counter offers sent so far
    counter: dict | None     # the last counter offer we sent
    negotiation_reason: str  # why the negotiator handed the thread to the operator
    last_message_id: int     # mailbox cursor: the last message this thread has read
    conversation: list[dict] # the messages exchanged, for a vendor that plays a role
    log: list[str]           # decision log, one entry per step


def new_thread(vendor_id: str, last_quote: int | None = None) -> ThreadState:
    return {
        "vendor_id": vendor_id,
        "reply_text": "",
        "last_quote": last_quote,
        "round_no": 0,
        "followup_count": 0,
        "chase_count": 0,
        "label": "",
        "reason": "",
        "action": "",
        "quote": None,
        "quotes": [],
        "flags": [],
        "status": "open",
        "renegotiations": 0,
        "counter": None,
        "negotiation_reason": "",
        "last_message_id": 0,
        "conversation": [],
        "log": [],
    }
