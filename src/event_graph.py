"""Fan out one vendor thread per vendor, then join once. The `Send` primitive.

The vendor graph passed in must be stateless (compiled without a checkpointer): this
graph owns the checkpoint for the whole event, and each branch returns a small result
that the `results` reducer appends. The waiting workflow in Part 8d keeps one
checkpointed thread per vendor instead, because a parked thread has to be addressable
by its own thread id.
"""
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.state import new_thread


class EventState(TypedDict):
    event_name: str
    track: str
    vendor_ids: list[str]
    results: Annotated[list[dict], operator.add]   # reducer: every branch appends
    log: list[str]


def new_event(event_name: str, track: str, vendor_ids: list[str]) -> EventState:
    return {
        "event_name": event_name,
        "track": track,
        "vendor_ids": list(vendor_ids),
        "results": [],
        "log": [],
    }


def build_event_graph(vendor_graph, event_name: str, track: str):
    def fan_out(state: EventState):
        """One Send per vendor. Each branch gets only its own payload."""
        return [
            Send(
                "vendor_thread",
                {"vendor_id": vendor_id, "event_name": event_name, "track": track},
            )
            for vendor_id in state["vendor_ids"]
        ]

    def vendor_thread(payload: dict) -> dict:
        vendor_id = payload["vendor_id"]
        state = vendor_graph.invoke(new_thread(vendor_id))
        return {
            "results": [
                {
                    "vendor_id": vendor_id,
                    "status": state["status"],
                    "quote": state["quote"],
                    "flags": state["flags"],
                    # The vendor thread keeps the readable steps (outreach, classification,
                    # extraction, chases). The supervisor merges them into the parent log so
                    # the UI can show what each vendor thread actually did.
                    "log": state["log"],
                }
            ]
        }

    def join(state: EventState) -> dict:
        # Sort only for the log: the reducer keeps completion order, the report does not.
        ordered = sorted(state["results"], key=lambda result: result["vendor_id"])
        ids = ", ".join(result["vendor_id"] for result in ordered)
        return {"log": state["log"] + [f"joined {len(ordered)} vendors: {ids}"]}

    builder = StateGraph(EventState)
    builder.add_node("vendor_thread", vendor_thread)
    # defer=True: run once, after every parallel branch has written its result.
    builder.add_node("join", join, defer=True)
    builder.add_conditional_edges(START, fan_out, ["vendor_thread"])
    builder.add_edge("vendor_thread", "join")
    builder.add_edge("join", END)
    return builder.compile()
