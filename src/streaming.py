"""F12: a tiny adapter over `graph.stream(..., stream_mode="updates")`.

The UI should not know which node produced a log line or how a resume command is built.
Both live in one place, so the same lines drive the Streamlit page and the tests.
"""
from langgraph.types import Command


def stream_updates(graph, payload, config, *, resume=False):
    """Yield `(node, update)` pairs as the graph runs. Stops at an interrupt, like invoke."""
    command = Command(resume=payload) if resume else payload
    options = {"stream_mode": "updates"}
    # LangGraph only implements durability="sync" when a checkpointer is attached (and
    # raises a bare AttributeError otherwise), so ask only when there is one.
    if getattr(graph, "checkpointer", None) is not None:
        options["durability"] = "sync"
    for chunk in graph.stream(command, config, **options):
        for node, update in chunk.items():
            # LangGraph emits {"__interrupt__": (Interrupt(...),)} at a pause. The caller
            # reads the payload from pending_payload; it is not a node update.
            if node.startswith("__"):
                continue
            yield node, update


def log_lines(stream):
    """Flatten the `log` list from every update, in the order the graph wrote them."""
    for _, update in stream:
        if not isinstance(update, dict):
            continue
        for entry in update.get("log") or []:
            yield entry


def node_names(stream):
    """The nodes that ran, in order. Useful in a progress header or a test."""
    for node, _ in stream:
        yield node
