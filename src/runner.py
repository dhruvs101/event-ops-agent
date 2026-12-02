"""Start, resume or skip vendor threads, so a restart never loses or repeats work."""
from langgraph.types import Command

from src.rules import ELIGIBLE
from src.state import new_thread


def thread_config(event_name: str, key: str) -> dict:
    """The thread_id is the key the checkpointer saves this thread's state under."""
    return {"configurable": {"thread_id": f"{event_name}:{key}"}}


def track_thread_config(event_name: str, track: str) -> dict:
    return thread_config(event_name, f"track:{track}")


def run_or_resume(graph, config: dict, initial_state: dict):
    """Returns ("started" | "waiting" | "resumed" | "skipped", state)."""
    snapshot = graph.get_state(config)
    # durability="sync" saves each step's checkpoint before the next step starts, so even a
    # hard kill loses at most the step that was running.
    if not snapshot.values:  # this thread has never been saved
        return "started", graph.invoke(initial_state, config, durability="sync")
    if snapshot.interrupts:  # paused, asking the operator. Do not re-run it.
        return "waiting", snapshot.values
    if snapshot.next:  # saved, but stopped before reaching the end
        return "resumed", graph.invoke(None, config, durability="sync")
    return "skipped", snapshot.values  # already finished


def run_event(graph, event_name: str, vendor_ids: list[str]) -> dict:
    results = {}
    for vendor_id in vendor_ids:
        config = thread_config(event_name, vendor_id)
        results[vendor_id] = run_or_resume(graph, config, new_thread(vendor_id))
    return results


def pending_payload(graph, config: dict):
    """What the operator is being asked, or None if this thread is not waiting."""
    snapshot = graph.get_state(config)
    return snapshot.interrupts[0].value if snapshot.interrupts else None


def decide(graph, config: dict, decision: dict) -> dict:
    """Answer a paused thread, e.g. {"decision": "accept"}. It continues from where it paused."""
    payload = pending_payload(graph, config)
    if payload is None:
        raise ValueError("this thread is not waiting for a decision")
    # Check the answer BEFORE resuming. LangGraph saves a resume value even if the node then
    # fails on it, so a bad answer sent into the graph would be replayed on every retry.
    answer = decision.get("decision")
    if answer not in payload["options"]:
        raise ValueError(f"decision must be {' or '.join(payload['options'])}, not {answer!r}")
    return graph.invoke(Command(resume=decision), config, durability="sync")


def collect_quotes(vendor_graph, event_name: str, vendor_ids: list[str]) -> list[dict]:
    """The quotes of every vendor thread that may enter the shortlist."""
    quotes = []
    for vendor_id in vendor_ids:
        values = vendor_graph.get_state(thread_config(event_name, vendor_id)).values
        if values and values["status"] in ELIGIBLE:
            quotes.append(
                {
                    "vendor_id": vendor_id,
                    "price_per_head": values["quote"]["price_per_head"],
                    "advance_pct": values["quote"]["advance_pct"],
                    "status": values["status"],
                }
            )
    return quotes
