"""The per-track graph: compare the vendors' quotes, then pause for the operator's approval."""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.rules import shortlist, track_flags


class TrackState(TypedDict):
    event_name: str
    track: str
    quotes: list[dict]      # one entry per eligible vendor
    shortlist: list[dict]   # the best few, cheapest first
    flags: list[str]        # track-level rule breaks, e.g. only_one_vendor_left
    decision: str           # the operator's answer
    status: str             # open, approved or rejected
    log: list[str]


def new_track(event_name: str, track: str, quotes: list[dict]) -> TrackState:
    return {
        "event_name": event_name,
        "track": track,
        "quotes": quotes,
        "shortlist": [],
        "flags": [],
        "decision": "",
        "status": "open",
        "log": [],
    }


def compare(state: TrackState) -> dict:
    ranked = shortlist(state["quotes"])
    flags = track_flags(state["quotes"])
    ids = ", ".join(q["vendor_id"] for q in ranked) or "none"
    entry = f'{state["track"]}: compared {len(state["quotes"])} quotes, shortlist: {ids}'
    if flags:
        entry += f" (rule break: {', '.join(flags)})"
    return {"shortlist": ranked, "flags": flags, "log": state["log"] + [entry]}


def approve(state: TrackState) -> dict:
    """Pause and ask the operator. Resumes with {"decision": "approve" | "reject"}."""
    answer = interrupt(
        {
            "kind": "rule_break" if state["flags"] else "shortlist",
            "track": state["track"],
            "flags": state["flags"],
            "shortlist": state["shortlist"],
            "options": ["approve", "reject"] if state["shortlist"] else ["reject"],
        }
    )
    decision = answer.get("decision")
    if decision not in ("approve", "reject"):
        raise ValueError(f"decision must be approve or reject, not {decision!r}")
    if decision == "approve" and not state["shortlist"]:
        raise ValueError("cannot approve an empty shortlist")
    entry = f'{state["track"]}: operator decided: {decision}'
    return {
        "decision": decision,
        "status": "approved" if decision == "approve" else "rejected",
        "log": state["log"] + [entry],
    }


def build_track_graph(checkpointer=None):
    builder = StateGraph(TrackState)
    builder.add_node("compare", compare)
    builder.add_node("approve", approve)
    builder.add_edge(START, "compare")
    builder.add_edge("compare", "approve")
    builder.add_edge("approve", END)
    return builder.compile(checkpointer=checkpointer)
