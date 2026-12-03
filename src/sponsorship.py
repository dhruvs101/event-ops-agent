"""The sponsorship thread as a LangGraph graph.

It mirrors the vendor thread, but the money is income, not spend, and the labels are the
sponsorship set. The graph is deliberately small:

    pitch -> classify -> (details | counter | chase)* -> confirm | escalate | drop

Every amount that can reach the ledger is read from the reply in code. The model classifies
intent; it never decides what a cafe promised.
"""
from langgraph.graph import END, START, StateGraph

from src import llm
from src.agreements import build_agreement, write_agreement
from src.classifier import classify_reply
from src.pitch import draft_pitch
from src.sponsor_state import SponsorState
from src.vendor_service import prices_in

MAX_DETAILS = 1
MAX_CHASES = 2
MAX_COUNTERS = 1

LABEL_TO_ACTION = {
    "interested": "handle_offer",
    "counter": "handle_offer",
    "wants_details": "send_details",
    "declined": "drop",
    "no_response": "chase",
}


def _reply(cafe_service, cafe_id, conversation):
    return cafe_service.reply(cafe_id, conversation)


def _amount(reply_text: str) -> int | None:
    """The first rupee amount in the reply, or None. No arithmetic, no guessing."""
    amounts = prices_in(reply_text)
    return amounts[0] if amounts else None


def _contact_body(kind: str, ask_inr: int, package: str) -> str:
    if kind == "details":
        return (
            f"Thank you for your interest. The package includes {package}. "
            f"We are asking for Rs {ask_inr} towards the event."
        )
    if kind == "counter":
        return (
            f"Thank you for the offer. To make the event work we need Rs {ask_inr}. "
            "Could you consider that amount?"
        )
    return "Checking in again: are you still able to sponsor the event?"


class ScriptedCafeService:
    """Canned cafe replies, derived from the directory. No model call, no quota."""

    def __init__(self, cafes: list[dict]):
        self.cafes = {cafe["cafe_id"]: cafe for cafe in cafes}

    def send(self, cafe_id: str, kind: str, body: str) -> None:
        if cafe_id not in self.cafes:
            raise KeyError(f"unknown cafe {cafe_id!r}")

    def reply(self, cafe_id: str, conversation: list[dict]) -> str:
        cafe = self.cafes[cafe_id]
        agent_turns = [m for m in conversation if m.get("role") == "agent"]
        if not agent_turns:
            return ""
        kind = agent_turns[-1].get("kind", "pitch")
        high = max(cafe["budget_range"])
        if cafe.get("declines"):
            return "We are not able to sponsor this event."
        if kind == "pitch":
            if cafe.get("past_sponsor"):
                return f"We are interested. We can sponsor Rs {high}."
            return "Please send the audience details and the package first."
        if kind == "details":
            return f"Thank you for the details. We can sponsor Rs {high}."
        if kind == "counter":
            return f"We can stretch to Rs {high}."
        if kind == "chase":
            return f"Sorry for the delay. We can sponsor Rs {high}."
        return ""


def build_sponsor_graph(
    event: dict,
    cafe: dict,
    *,
    ledger=None,
    cafe_service,
    client=None,
    checkpointer=None,
    out_dir: str = "output",
    ask_inr: int | None = None,
    min_accept_inr: int | None = None,
    max_counters: int = MAX_COUNTERS,
    max_details: int = MAX_DETAILS,
    max_chases: int = MAX_CHASES,
    pitcher=None,
):
    """Compile one cafe's sponsorship thread."""
    cafe_id = cafe["cafe_id"]
    ask = ask_inr if ask_inr is not None else event.get("sponsorship_target_inr", 0)
    minimum = (
        min_accept_inr
        if min_accept_inr is not None
        else event.get("sponsorship_min_inr", ask // 2)
    )
    package = event.get("sponsorship_package", "logo on the posters")
    pitcher = pitcher or draft_pitch

    def pitch(state: SponsorState) -> dict:
        draft = pitcher(event, cafe)
        body = draft["body"]
        subject = draft.get("subject", "")
        conversation = state["conversation"] + [
            {"role": "agent", "kind": "pitch", "round": 1, "subject": subject, "body": body}
        ]
        if hasattr(cafe_service, "send"):
            cafe_service.send(cafe_id, "pitch", body)
        reply = _reply(cafe_service, cafe_id, conversation)
        return {
            "round_no": 1,
            "reply_text": reply,
            "conversation": conversation + [{"role": "vendor", "body": reply}],
            "action": "pitch",
            "log": state["log"]
            + [f"{cafe_id}: pitch drafted: {subject}", f"{cafe_id}: cafe replied: {reply!r}"],
        }

    def classify(state: SponsorState) -> dict:
        result = classify_reply(
            state["reply_text"],
            last_quote=state["offer_inr"],
            label_set="sponsorship",
            client=client,
        )
        return {
            "label": result.label,
            "reason": result.reason,
            "log": state["log"] + [f"{cafe_id}: classified as {result.label} ({result.reason})"],
        }

    def route_by_label(state: SponsorState) -> str:
        label = state["label"]
        if label == "wants_details" and state["details_sent"] >= max_details:
            return "tentative"
        if label == "no_response" and state["chase_count"] >= max_chases:
            return "drop"
        return LABEL_TO_ACTION[label]

    def handle_offer(state: SponsorState) -> dict:
        offer = _amount(state["reply_text"])
        if offer is None:
            return {
                "action": "handle_offer",
                "status": "needs_review",
                "flags": ["amount_missing"],
                "log": state["log"] + [f"{cafe_id}: offer had no amount"],
            }
        flags = [] if offer >= minimum else ["below_minimum"]
        entries = [f"{cafe_id}: offer Rs {offer} (minimum Rs {minimum})"]
        if flags:
            entries.append(f"{cafe_id}: rule break: {', '.join(flags)}")
        base = {"offer_inr": offer, "flags": flags}
        if not flags:
            return {
                **base,
                "action": "confirm",
                "status": "interested",
                "log": state["log"] + entries,
            }
        if state["renegotiations"] < max_counters:
            return {
                **base,
                "action": "counter",
                "status": "needs_negotiation",
                "log": state["log"] + entries,
            }
        # No counter left. The offer is real money but below the floor: track it, then
        # hand the decision to the operator. A tentative entry never changes the balance.
        if ledger is not None:
            ledger.promise_sponsorship(event, cafe_id, offer, round_no=state["round_no"])
        entries.append(f"{cafe_id}: tentative Rs {offer} recorded, awaiting operator")
        return {
            **base,
            "action": "escalate",
            "status": "needs_approval",
            "log": state["log"] + entries,
        }

    def _send_and_reply(state: SponsorState, kind: str, body: str, action: str) -> dict:
        round_no = state["round_no"] + 1
        conversation = state["conversation"] + [
            {"role": "agent", "kind": kind, "round": round_no, "body": body}
        ]
        if hasattr(cafe_service, "send"):
            cafe_service.send(cafe_id, kind, body)
        reply = _reply(cafe_service, cafe_id, conversation)
        return {
            "action": action,
            "round_no": round_no,
            "reply_text": reply,
            "conversation": conversation + [{"role": "vendor", "body": reply}],
            "status": "open",
            "log": state["log"] + [f"{cafe_id}: sent {kind} (round {round_no})"],
        }

    def send_details(state: SponsorState) -> dict:
        body = _contact_body("details", ask, package)
        return {
            **_send_and_reply(state, "details", body, "send_details"),
            "details_sent": state["details_sent"] + 1,
        }

    def counter(state: SponsorState) -> dict:
        body = _contact_body("counter", ask, package)
        return {
            **_send_and_reply(state, "counter", body, "counter"),
            "renegotiations": state["renegotiations"] + 1,
            "counter": {"ask_inr": ask, "from_offer_inr": state["offer_inr"]},
        }

    def chase(state: SponsorState) -> dict:
        body = _contact_body("chase", ask, package)
        return {
            **_send_and_reply(state, "chase", body, "chase"),
            "chase_count": state["chase_count"] + 1,
        }

    def confirm(state: SponsorState) -> dict:
        amount = state["offer_inr"] if state["offer_inr"] is not None else state["ask_inr"]
        agreement = build_agreement(event, cafe, amount, package)
        path = write_agreement(agreement, out_dir)
        if ledger is not None:
            ledger.confirm_sponsorship(event, cafe_id, amount)
        return {
            "action": "confirm",
            "status": "confirmed",
            "committed_inr": amount,
            "log": state["log"]
            + [f"{cafe_id}: confirmed Rs {amount}, agreement {path}"],
        }

    def escalate(state: SponsorState) -> dict:
        return {
            "action": "escalate",
            "status": "needs_approval",
            "log": state["log"] + [f"{cafe_id}: handed to the operator"],
        }

    def tentative(state: SponsorState) -> dict:
        return {
            "action": "tentative",
            "status": "tentative",
            "log": state["log"] + [f"{cafe_id}: still wants details, no money promised"],
        }

    def drop(state: SponsorState) -> dict:
        status = "declined" if state["label"] == "declined" else "dropped"
        return {
            "action": "drop",
            "status": status,
            "log": state["log"] + [f"{cafe_id}: {status}"],
        }

    def route_after_offer(state: SponsorState) -> str:
        """The offer node either confirms, counters once, escalates, or stops for review."""
        action = state["action"]
        return action if action in {"counter", "confirm", "escalate", "drop"} else "handle_offer"

    def route_after_contact(state: SponsorState) -> str:
        """After a contact the cafe replies again, so classify it. Terminal actions end."""
        action = state["action"]
        if action in {"send_details", "counter", "chase"}:
            return "classify"
        return action if action in {"confirm", "escalate", "tentative", "drop"} else "drop"

    builder = StateGraph(SponsorState)
    builder.add_node("pitch", pitch)
    builder.add_node("classify", classify)
    builder.add_node("handle_offer", handle_offer)
    builder.add_node("send_details", send_details)
    builder.add_node("counter", counter)
    builder.add_node("chase", chase)
    builder.add_node("confirm", confirm)
    builder.add_node("escalate", escalate)
    builder.add_node("tentative", tentative)
    builder.add_node("drop", drop)

    builder.add_edge(START, "pitch")
    builder.add_edge("pitch", "classify")
    builder.add_conditional_edges(
        "classify",
        route_by_label,
        {
            "handle_offer": "handle_offer",
            "send_details": "send_details",
            "chase": "chase",
            "drop": "drop",
            "tentative": "tentative",
        },
    )
    builder.add_conditional_edges(
        "handle_offer",
        route_after_offer,
        {
            "counter": "counter",
            "confirm": "confirm",
            "escalate": "escalate",
            "drop": "drop",
            "handle_offer": END,
        },
    )
    for node in ("send_details", "counter", "chase"):
        builder.add_conditional_edges(
            node,
            route_after_contact,
            {
                "classify": "classify",
                "confirm": "confirm",
                "escalate": "escalate",
                "tentative": "tentative",
                "drop": "drop",
            },
        )
    for end_node in ("confirm", "escalate", "tentative", "drop"):
        builder.add_edge(end_node, END)

    return builder.compile(checkpointer=checkpointer)
