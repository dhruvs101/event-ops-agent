"""The per-vendor thread as a LangGraph graph: contact, classify, route, loop on gaps or silence."""
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.classifier import classify_reply
from src.event_spec import track_budget
from src.extractor import ExtractionError, extract_quote
from src.mock_vendor import get_reply
from src.rules import quote_flags
from src.state import ThreadState
from src.vendor_profile import PROFILES

MAX_FOLLOWUPS = 2
MAX_CHASES = 2

# Which node handles which classification label.
LABEL_TO_NODE = {
    "quote_received": "handle_quote",
    "detail_missing": "ask_followup",
    "price_moved": "renegotiate",
    "declined": "drop_thread",
    "no_response": "chase",
}
# The router can also answer "give_up" when a limit is reached.
ROUTES = {**LABEL_TO_NODE, "give_up": "drop_thread"}


def route_by_label(state: ThreadState) -> str:
    """Router for the conditional edge: return the label, or "give_up" when a limit is hit."""
    label = state["label"]
    if label == "detail_missing" and state["followup_count"] >= MAX_FOLLOWUPS:
        return "give_up"
    if label == "no_response" and state["chase_count"] >= MAX_CHASES:
        return "give_up"
    return label


def _counter_body(decision: dict) -> str:
    return (
        f"We can offer Rs {decision['price_per_head']} per head with "
        f"{decision['advance_pct']}% advance. Can you confirm?"
    )


def _ruling_from(state: ThreadState, event: dict, track: str) -> dict:
    """The permission an operator's 'accept' implies, or {} if it implies none."""
    quote = state["quote"]
    if quote is None:
        return {}
    ruling = {}
    if "advance_above_limit" in state["flags"] and quote.get("advance_pct") is not None:
        ruling["max_advance_pct"] = quote["advance_pct"]
    if "over_budget" in state["flags"]:
        overage = quote["price_per_head"] * event["people"] - track_budget(event, track)
        if overage > 0:
            ruling["over_budget_tolerance_inr"] = overage
    return ruling


def reply_entry(vendor_id: str, reply: str) -> str:
    return f"{vendor_id}: vendor replied: {reply!r}" if reply else f"{vendor_id}: no reply"


def drop_thread(state: ThreadState) -> dict:
    if state["label"] == "declined":
        why = "vendor declined"
    else:
        why = f'gave up, follow-ups: {state["followup_count"]}, chases: {state["chase_count"]}'
    entry = f'{state["vendor_id"]}: routed to drop_thread ({why})'
    return {"action": "drop_thread", "status": "dropped", "log": state["log"] + [entry]}


def _reply_text(vendor, vendor_id, kind, round_no, conversation):
    """Call a VendorService if it has reply(), otherwise the legacy callable."""
    if hasattr(vendor, "reply"):
        return vendor.reply(vendor_id, conversation)
    return vendor(vendor_id, kind, round_no)


def _outreach_body(event, track):
    if event:
        return (
            f"Hello, we are organising {event['name']} for {event['people']} people "
            f"on {event['date']}. Can you quote for {track}?"
        )
    return "Hello, can you send a quote for our event?"


def _contact_body(kind, round_no, event):
    if kind == "followup":
        return f"Following up on our enquiry (round {round_no}). Could you send the details?"
    return f"Checking in again (round {round_no}). Are you able to quote?"


def build_graph(
    client=None,
    vendor=get_reply,
    checkpointer=None,
    event=None,
    track="catering",
    mailbox=None,
    clock=None,
    event_name="event",
    delay_for=None,
    drafter=None,
    contact_drafter=None,
    negotiator=None,
    rulings=None,
    on_ruling=None,
):
    """The per-vendor thread.

    With no mailbox this is the synchronous Part 2 graph: every contact returns a reply
    immediately. With a mailbox, a contact schedules the vendor's reply for a future day
    and the thread parks in await_reply until tick() resumes it.

    drafter, negotiator, rulings and on_ruling are Part 9's additions. They are optional so
    the synchronous path keeps its old behaviour, and every old test keeps passing.
    """
    waiting = mailbox is not None
    if waiting and checkpointer is None:
        raise ValueError("a waiting graph needs a checkpointer: a parked thread must be saved")
    delay_for = delay_for or (lambda vendor_id: 0)
    rulings = rulings or {}

    def thread_key(vendor_id: str) -> str:
        return f"{event_name}:{vendor_id}"

    def outreach(state: ThreadState) -> dict:
        vendor_id = state["vendor_id"]
        profile = PROFILES.get(vendor_id)
        if drafter is not None and event is not None and profile is not None:
            draft = drafter(event, profile)
            body = draft["body"]
            subject = draft.get("subject", "")
            opening = f"{vendor_id}: outreach drafted: {subject}"
        else:
            body = _outreach_body(event, track)
            subject = ""
            opening = f"{vendor_id}: outreach sent"
        conversation = state["conversation"] + [
            {
                "role": "agent",
                "kind": "outreach",
                "round": 1,
                "subject": subject,
                "body": body,
            }
        ]
        if hasattr(vendor, "send"):
            vendor.send(vendor_id, "outreach", body)
        reply = _reply_text(vendor, vendor_id, "outreach", 1, conversation)
        update = {
            "round_no": 1,
            "reply_text": "" if waiting else reply,
            "conversation": conversation + [{"role": "vendor", "body": reply}],
        }
        entries = [opening]
        if waiting:
            deliver_at = clock.now() + delay_for(vendor_id)
            mailbox.send(
                thread_key(vendor_id),
                reply,
                deliver_at=deliver_at,
                ref=f"{thread_key(vendor_id)}:outreach:1",
            )
            update.update({"status": "waiting", "action": "outreach"})
            entries.append(f"{vendor_id}: reply scheduled for day {deliver_at}")
        else:
            entries.append(reply_entry(vendor_id, reply))
        update["log"] = state["log"] + entries
        return update

    def classify(state: ThreadState) -> dict:
        result = classify_reply(
            state["reply_text"], last_quote=state["last_quote"], client=client
        )
        entry = f'{state["vendor_id"]}: classified as {result.label} ({result.reason})'
        return {"label": result.label, "reason": result.reason, "log": state["log"] + [entry]}

    def await_reply(state: ThreadState) -> dict:
        vendor_id = state["vendor_id"]
        key = thread_key(vendor_id)
        message = mailbox.take(key, after_id=state["last_message_id"], now=clock.now())
        if message is None:
            # Park. The checkpointer saves this point; tick() resumes with the message.
            message = interrupt(
                {"kind": "waiting", "vendor_id": vendor_id, "thread_key": key, "day": clock.now()}
            )
        if not isinstance(message, dict) or "id" not in message or "body" not in message:
            raise ValueError("await_reply needs a mailbox message with id and body")
        entry = f"{vendor_id}: reply delivered (message {message['id']})"
        return {
            "reply_text": message["body"],
            "last_message_id": message["id"],
            "status": "open",
            "action": "await_reply",
            "log": state["log"] + [entry],
        }

    def handle_quote(state: ThreadState) -> dict:
        vendor_id = state["vendor_id"]
        entries = [f"{vendor_id}: routed to handle_quote"]
        try:
            quote = extract_quote(state["reply_text"], client=client)
        except ExtractionError as error:
            entries.append(f"{vendor_id}: could not extract a quote ({error})")
            return {"action": "handle_quote", "status": "needs_review", "log": state["log"] + entries}
        quote_dict = quote.model_dump()
        previous = state["quote"]["price_per_head"] if state["quote"] else state["last_quote"]
        advance = f"{quote.advance_pct}%" if quote.advance_pct is not None else "not mentioned"
        entries.append(
            f"{vendor_id}: extracted quote: Rs {quote.price_per_head} per head, advance {advance}"
        )
        # Rules need the event spec. Without one, no rule is checked.
        raw_flags = quote_flags(quote_dict, event, track) if event else []
        flags = quote_flags(quote_dict, event, track, rulings) if event else []
        cleared = [flag for flag in raw_flags if flag not in flags]
        if cleared:
            entries.append(f"{vendor_id}: operator ruling cleared: {', '.join(cleared)}")
        if flags:
            entries.append(f"{vendor_id}: rule break: {', '.join(flags)}")
        return {
            "action": "handle_quote",
            "status": "needs_approval" if flags else "quoted",
            "quote": quote_dict,
            "quotes": state["quotes"] + [{**quote_dict, "vendor_id": vendor_id}],
            "last_quote": previous if previous is not None else state["last_quote"],
            "flags": flags,
            "log": state["log"] + entries,
        }

    def route_after_quote(state: ThreadState) -> str:
        """After a quote: stop, negotiate, or ask the operator."""
        if not state["flags"]:
            return "end"
        # A negotiator gets the first shot at an over-budget quote. Other rule breaks
        # (an advance over the limit) still belong to the operator.
        if negotiator is not None and "over_budget" in state["flags"]:
            return "renegotiate"
        return "escalate"

    def renegotiate(state: ThreadState) -> dict:
        vendor_id = state["vendor_id"]
        if negotiator is None:
            entry = f"{vendor_id}: routed to renegotiate"
            return {
                "action": "renegotiate",
                "status": "needs_negotiation",
                "log": state["log"] + [entry],
            }

        entries = [f"{vendor_id}: routed to renegotiate"]
        from_quote = state["action"] == "handle_quote" and state["quote"] is not None
        if from_quote:
            quote_dict = state["quote"]
            previous = state["last_quote"]
            history = state["quotes"]
        else:
            try:
                quote_dict = extract_quote(state["reply_text"], client=client).model_dump()
            except ExtractionError as error:
                entries.append(f"{vendor_id}: could not extract a quote ({error})")
                return {
                    "action": "renegotiate",
                    "status": "needs_review",
                    "log": state["log"] + entries,
                }
            previous = state["quote"]["price_per_head"] if state["quote"] else state["last_quote"]
            history = state["quotes"] + [{**quote_dict, "vendor_id": vendor_id}]
            entries.append(
                f"{vendor_id}: extracted quote: Rs {quote_dict['price_per_head']} per head"
            )

        decision = negotiator(vendor_id, quote_dict, history, state["renegotiations"])
        action = decision.get("action")
        base = {
            "quote": quote_dict,
            "quotes": history,
            "last_quote": previous if previous is not None else state["last_quote"],
        }

        if action == "counter":
            round_no = state["round_no"] + 1
            body = _counter_body(decision)
            conversation = state["conversation"] + [
                {"role": "agent", "kind": "counter", "round": round_no, "body": body}
            ]
            if hasattr(vendor, "send"):
                vendor.send(vendor_id, "counter", body)
            reply = _reply_text(vendor, vendor_id, "counter", round_no, conversation)
            update = {
                **base,
                "action": "counter",
                "counter": decision,
                "renegotiations": state["renegotiations"] + 1,
                "round_no": round_no,
                "reply_text": "" if waiting else reply,
                "conversation": conversation + [{"role": "vendor", "body": reply}],
            }
            entries.append(
                f"{vendor_id}: counter offered: Rs {decision['price_per_head']} per head, "
                f"advance {decision['advance_pct']}%"
            )
            if decision.get("clamped"):
                entries.append(f"{vendor_id}: counter clamped to the guardrails")
            if waiting:
                deliver_at = clock.now() + delay_for(vendor_id)
                mailbox.send(
                    thread_key(vendor_id),
                    reply,
                    deliver_at=deliver_at,
                    ref=f"{thread_key(vendor_id)}:counter:{round_no}",
                )
                update["status"] = "waiting"
                entries.append(f"{vendor_id}: reply scheduled for day {deliver_at}")
            else:
                update["status"] = "open"
                entries.append(reply_entry(vendor_id, reply))
            update["log"] = state["log"] + entries
            return update

        flags = quote_flags(quote_dict, event, track, rulings) if event else []
        if action == "accept" and not flags:
            entries.append(f"{vendor_id}: negotiator accepted the quote")
            return {
                **base,
                "action": "accept_quote",
                "status": "quoted",
                "flags": [],
                "negotiation_reason": "",
                "log": state["log"] + entries,
            }

        reason = decision.get("reason", "rules_after_accept")
        if not flags:
            flags = ["negotiation_failed"]
        entries.append(f"{vendor_id}: negotiator escalated: {reason}")
        return {
            **base,
            "action": "escalate",
            "status": "needs_approval",
            "flags": flags,
            "negotiation_reason": reason,
            "log": state["log"] + entries,
        }

    def route_after_negotiation(state: ThreadState) -> str:
        if state["action"] == "counter":
            return "await_reply" if waiting else "classify"
        if state["action"] == "escalate":
            return "escalate"
        return "end"  # the placeholder path, or an accepted quote

    def escalate(state: ThreadState) -> dict:
        """Pause the thread and ask the operator. Resumes with {"decision": "accept" | "reject"}."""
        vendor_id = state["vendor_id"]
        answer = interrupt(
            {
                "kind": "rule_break",
                "vendor_id": vendor_id,
                "flags": state["flags"],
                "quote": state["quote"],
                "reason": state.get("negotiation_reason", ""),
                "options": ["accept", "reject"],
            }
        )
        decision = answer.get("decision")
        if decision not in ("accept", "reject"):
            raise ValueError(f"decision must be accept or reject, not {decision!r}")
        status = "approved_exception" if decision == "accept" else "dropped"
        entries = [f"{vendor_id}: operator decided: {decision}"]
        if decision == "accept" and on_ruling is not None and event is not None:
            ruling = _ruling_from(state, event, track)
            if ruling:
                on_ruling(ruling)
                entries.append(f"{vendor_id}: ruling recorded: {ruling}")
        return {"action": "escalate", "status": status, "log": state["log"] + entries}

    def make_contact_node(action: str, kind: str, count_key: str):
        """Node that contacts the vendor again (follow-up or chase)."""

        def node(state: ThreadState) -> dict:
            vendor_id = state["vendor_id"]
            count = state[count_key] + 1
            round_no = state["round_no"] + 1
            if contact_drafter is not None:
                body = contact_drafter(event, vendor_id, kind, round_no)
            else:
                body = _contact_body(kind, round_no, event)
            conversation = state["conversation"] + [
                {
                    "role": "agent",
                    "kind": kind,
                    "round": round_no,
                    "body": body,
                }
            ]
            if hasattr(vendor, "send"):
                vendor.send(vendor_id, kind, conversation[-1]["body"])
            reply = _reply_text(vendor, vendor_id, kind, round_no, conversation)
            update = {
                "action": action,
                count_key: count,
                "round_no": round_no,
                "reply_text": "" if waiting else reply,
                "conversation": conversation + [{"role": "vendor", "body": reply}],
            }
            entries = [f"{vendor_id}: routed to {action} (attempt {count})"]
            if waiting:
                deliver_at = clock.now() + delay_for(vendor_id)
                mailbox.send(
                    thread_key(vendor_id),
                    reply,
                    deliver_at=deliver_at,
                    ref=f"{thread_key(vendor_id)}:{kind}:{round_no}",
                )
                update["status"] = "waiting"
                entries.append(f"{vendor_id}: reply scheduled for day {deliver_at}")
            else:
                entries.append(reply_entry(vendor_id, reply))
            update["log"] = state["log"] + entries
            return update

        return node

    builder = StateGraph(ThreadState)
    builder.add_node("outreach", outreach)
    builder.add_node("classify", classify)
    builder.add_node("handle_quote", handle_quote)
    builder.add_node("renegotiate", renegotiate)
    builder.add_node("drop_thread", drop_thread)
    builder.add_node("escalate", escalate)
    builder.add_node("ask_followup", make_contact_node("ask_followup", "followup", "followup_count"))
    builder.add_node("chase", make_contact_node("chase", "chase", "chase_count"))

    builder.add_edge(START, "outreach")
    if waiting:
        builder.add_node("await_reply", await_reply)
        builder.add_edge("outreach", "await_reply")
        builder.add_edge("await_reply", "classify")
        builder.add_edge("ask_followup", "await_reply")
        builder.add_edge("chase", "await_reply")
    else:
        builder.add_edge("outreach", "classify")
        builder.add_edge("ask_followup", "classify")
        builder.add_edge("chase", "classify")

    builder.add_conditional_edges("classify", route_by_label, ROUTES)
    builder.add_conditional_edges(
        "handle_quote",
        route_after_quote,
        {"renegotiate": "renegotiate", "escalate": "escalate", "end": END},
    )
    negotiation_routes = {"classify": "classify", "escalate": "escalate", "end": END}
    if waiting:
        negotiation_routes["await_reply"] = "await_reply"
    builder.add_conditional_edges("renegotiate", route_after_negotiation, negotiation_routes)
    for end_node in ("drop_thread", "escalate"):
        builder.add_edge(end_node, END)

    return builder.compile(checkpointer=checkpointer)
