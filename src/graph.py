"""The per-vendor thread as a LangGraph graph: classify one reply, then route to a branch."""
from langgraph.graph import END, START, StateGraph

from src.classifier import classify_reply
from src.state import ThreadState

# Which node handles which classification label.
LABEL_TO_NODE = {
    "quote_received": "handle_quote",
    "detail_missing": "ask_followup",
    "price_moved": "renegotiate",
    "declined": "drop_thread",
    "no_response": "chase",
}

# The status each branch leaves on the thread. Real behaviour comes later.
BRANCH_STATUS = {
    "handle_quote": "quoted",
    "ask_followup": "open",
    "renegotiate": "needs_negotiation",
    "drop_thread": "dropped",
    "chase": "open",
}


def route_by_label(state: ThreadState) -> str:
    """Router for the conditional edge: return the label, and the mapping picks the node."""
    return state["label"]


def make_action_node(action: str, status: str):
    """Placeholder end-of-thread node. It records the route; real behaviour comes later."""

    def node(state: ThreadState) -> dict:
        entry = f'{state["vendor_id"]}: routed to {action}'
        return {"action": action, "status": status, "log": state["log"] + [entry]}

    return node


def build_graph(client=None):
    def classify(state: ThreadState) -> dict:
        result = classify_reply(
            state["reply_text"], last_quote=state["last_quote"], client=client
        )
        entry = f'{state["vendor_id"]}: classified as {result.label} ({result.reason})'
        return {"label": result.label, "reason": result.reason, "log": state["log"] + [entry]}

    builder = StateGraph(ThreadState)
    builder.add_node("classify", classify)

    for node_name, status in BRANCH_STATUS.items():
        builder.add_node(node_name, make_action_node(node_name, status))
        builder.add_edge(node_name, END)

    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", route_by_label, LABEL_TO_NODE)

    return builder.compile()
