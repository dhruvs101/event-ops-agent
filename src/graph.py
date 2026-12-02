"""The per-vendor thread as a LangGraph graph: contact, classify, route, loop on gaps or silence."""
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.classifier import classify_reply
from src.extractor import ExtractionError, extract_quote
from src.mock_vendor import get_reply
from src.rules import quote_flags
from src.state import ThreadState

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


def route_after_quote(state: ThreadState) -> str:
    """After a quote is recorded: stop here, or ask the operator if a rule was broken."""
    return "escalate" if state["flags"] else "end"


def escalate(state: ThreadState) -> dict:
    """Pause the thread and ask the operator. Resumes with {"decision": "accept" | "reject"}."""
    vendor_id = state["vendor_id"]
    answer = interrupt(
        {
            "kind": "rule_break",
            "vendor_id": vendor_id,
            "flags": state["flags"],
            "quote": state["quote"],
            "options": ["accept", "reject"],
        }
    )
    decision = answer.get("decision")
    if decision not in ("accept", "reject"):
        raise ValueError(f"decision must be accept or reject, not {decision!r}")
    status = "approved_exception" if decision == "accept" else "dropped"
    entry = f"{vendor_id}: operator decided: {decision}"
    return {"action": "escalate", "status": status, "log": state["log"] + [entry]}


def reply_entry(vendor_id: str, reply: str) -> str:
    return f"{vendor_id}: vendor replied: {reply!r}" if reply else f"{vendor_id}: no reply"


def make_action_node(action: str, status: str):
    """Placeholder end-of-thread node. It records the route; real behaviour comes later."""

    def node(state: ThreadState) -> dict:
        entry = f'{state["vendor_id"]}: routed to {action}'
        return {"action": action, "status": status, "log": state["log"] + [entry]}

    return node


def drop_thread(state: ThreadState) -> dict:
    if state["label"] == "declined":
        why = "vendor declined"
    else:
        why = f'gave up, follow-ups: {state["followup_count"]}, chases: {state["chase_count"]}'
    entry = f'{state["vendor_id"]}: routed to drop_thread ({why})'
    return {"action": "drop_thread", "status": "dropped", "log": state["log"] + [entry]}


def make_contact_node(action: str, kind: str, count_key: str, vendor):
    """Node that contacts the vendor again (follow-up or chase) and stores the new reply."""

    def node(state: ThreadState) -> dict:
        vendor_id = state["vendor_id"]
        count = state[count_key] + 1
        round_no = state["round_no"] + 1
        reply = vendor(vendor_id, kind, round_no)
        entries = [
            f"{vendor_id}: routed to {action} (attempt {count})",
            reply_entry(vendor_id, reply),
        ]
        return {
            "action": action,
            count_key: count,
            "round_no": round_no,
            "reply_text": reply,
            "log": state["log"] + entries,
        }

    return node


def build_graph(client=None, vendor=get_reply, checkpointer=None, event=None, track="catering"):
    def outreach(state: ThreadState) -> dict:
        vendor_id = state["vendor_id"]
        reply = vendor(vendor_id, "outreach", 1)
        entries = [f"{vendor_id}: outreach sent", reply_entry(vendor_id, reply)]
        return {"round_no": 1, "reply_text": reply, "log": state["log"] + entries}

    def classify(state: ThreadState) -> dict:
        result = classify_reply(
            state["reply_text"], last_quote=state["last_quote"], client=client
        )
        entry = f'{state["vendor_id"]}: classified as {result.label} ({result.reason})'
        return {"label": result.label, "reason": result.reason, "log": state["log"] + [entry]}

    def handle_quote(state: ThreadState) -> dict:
        vendor_id = state["vendor_id"]
        entries = [f"{vendor_id}: routed to handle_quote"]
        try:
            quote = extract_quote(state["reply_text"], client=client)
        except ExtractionError as error:
            entries.append(f"{vendor_id}: could not extract a quote ({error})")
            return {"action": "handle_quote", "status": "needs_review", "log": state["log"] + entries}
        quote_dict = quote.model_dump()
        advance = f"{quote.advance_pct}%" if quote.advance_pct is not None else "not mentioned"
        entries.append(
            f"{vendor_id}: extracted quote: Rs {quote.price_per_head} per head, advance {advance}"
        )
        # Rules need the event spec. Without one, no rule is checked.
        flags = quote_flags(quote_dict, event, track) if event else []
        if flags:
            entries.append(f"{vendor_id}: rule break: {', '.join(flags)}")
        return {
            "action": "handle_quote",
            "status": "needs_approval" if flags else "quoted",
            "quote": quote_dict,
            "flags": flags,
            "log": state["log"] + entries,
        }

    builder = StateGraph(ThreadState)
    builder.add_node("outreach", outreach)
    builder.add_node("classify", classify)
    builder.add_node("handle_quote", handle_quote)
    builder.add_node("renegotiate", make_action_node("renegotiate", "needs_negotiation"))
    builder.add_node("drop_thread", drop_thread)
    builder.add_node("escalate", escalate)
    builder.add_node(
        "ask_followup", make_contact_node("ask_followup", "followup", "followup_count", vendor)
    )
    builder.add_node("chase", make_contact_node("chase", "chase", "chase_count", vendor))

    builder.add_edge(START, "outreach")
    builder.add_edge("outreach", "classify")
    builder.add_conditional_edges("classify", route_by_label, ROUTES)
    builder.add_conditional_edges(
        "handle_quote", route_after_quote, {"escalate": "escalate", "end": END}
    )
    for end_node in ("renegotiate", "drop_thread", "escalate"):
        builder.add_edge(end_node, END)
    # The loops: after contacting the vendor again, classify the new reply.
    builder.add_edge("ask_followup", "classify")
    builder.add_edge("chase", "classify")

    return builder.compile(checkpointer=checkpointer)
