"""The parent graph: one supervisor hands off to two track subgraphs, then joins once.

The supervisor is thin on purpose. It chooses the cafe targets (discovery is deterministic)
and hands off with `Command(goto=[Send(...), Send(...)])`. Each track runs as its own
subgraph; the parent owns the checkpoint, the reducers and the single operator approval.

The catering subgraph is the existing `Send` fan-out graph. The sponsorship subgraph is the
same shape over cafes. Neither subgraph knows about the other; the parent is the only place
that sees both result lists.
"""
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from src.agreements import build_agreement, write_agreement
from src.discovery import rank_cafes
from src.event_graph import build_event_graph, new_event
from src.rules import ELIGIBLE, shortlist
from src.sponsor_state import new_sponsor
from src.sponsorship import build_sponsor_graph


class SupervisorState(TypedDict):
    event: dict
    event_name: str
    catering_vendor_ids: list[str]
    cafes: list[dict]
    cafe_ids: list[str]
    results: Annotated[list[dict], operator.add]   # both tracks append here
    shortlists: dict                                # written once, by join
    decision: str
    status: str
    log: Annotated[list[str], operator.add]


class SponsorBatchState(TypedDict):
    cafe_ids: list[str]
    results: Annotated[list[dict], operator.add]
    log: Annotated[list[str], operator.add]


def new_supervisor_state(
    event: dict,
    event_name: str,
    catering_vendor_ids: list[str],
    cafes: list[dict],
) -> SupervisorState:
    return {
        "event": event,
        "event_name": event_name,
        "catering_vendor_ids": list(catering_vendor_ids),
        "cafes": list(cafes),
        "cafe_ids": [],
        "results": [],
        "shortlists": {},
        "decision": "",
        "status": "open",
        "log": [],
    }


def build_sponsorship_subgraph(
    *,
    event: dict,
    cafes: list[dict],
    ledger=None,
    cafe_service,
    client=None,
    out_dir: str = "output",
    pitcher=None,
):
    """Fan out one sponsorship thread per cafe, then join once."""
    by_id = {cafe["cafe_id"]: cafe for cafe in cafes}
    ask = event.get("sponsorship_target_inr", 0)
    package = event.get("sponsorship_package", "logo on the posters")

    def fan_out(state: SponsorBatchState):
        return [Send("cafe_thread", {"cafe_id": cafe_id}) for cafe_id in state["cafe_ids"]]

    def cafe_thread(payload: dict) -> dict:
        cafe = by_id[payload["cafe_id"]]
        graph = build_sponsor_graph(
            event,
            cafe,
            ledger=ledger,
            cafe_service=cafe_service,
            client=client,
            out_dir=out_dir,
            ask_inr=ask,
            pitcher=pitcher,
        )
        state = graph.invoke(new_sponsor(cafe["cafe_id"], ask, package))
        return {
            "results": [
                {
                    "track": "sponsorship",
                    "cafe_id": cafe["cafe_id"],
                    "cafe_name": cafe["name"],
                    "status": state["status"],
                    "offer_inr": state["offer_inr"],
                    "committed_inr": state["committed_inr"],
                    "flags": state["flags"],
                }
            ],
            "log": state["log"],
        }

    def join(state: SponsorBatchState) -> dict:
        ids = ", ".join(sorted(result["cafe_id"] for result in state["results"]))
        return {"log": [f"sponsorship: joined {len(state['results'])} cafes: {ids or 'none'}"]}

    builder = StateGraph(SponsorBatchState)
    builder.add_node("cafe_thread", cafe_thread)
    builder.add_node("join", join, defer=True)
    builder.add_conditional_edges(START, fan_out, ["cafe_thread"])
    builder.add_edge("cafe_thread", "join")
    builder.add_edge("join", END)
    return builder.compile()


def build_supervisor_graph(
    *,
    event: dict,
    event_name: str,
    vendor_graph,
    cafes: list[dict],
    cafe_service,
    ledger=None,
    sponsor_client=None,
    out_dir: str = "output",
    pitcher=None,
    checkpointer=None,
):
    """Compile the parent graph. The catering and sponsorship subgraphs are invoked inside
    their wrapper nodes, so each track can keep its own state schema."""
    catering = build_event_graph(vendor_graph, event_name, "catering")
    sponsorship = build_sponsorship_subgraph(
        event=event,
        cafes=cafes,
        ledger=ledger,
        cafe_service=cafe_service,
        client=sponsor_client,
        out_dir=out_dir,
        pitcher=pitcher,
    )
    by_id = {cafe["cafe_id"]: cafe for cafe in cafes}

    def supervise(state: SupervisorState):
        target = state["event"].get("sponsorship_target_inr", 0)
        ranked = rank_cafes(state["event"], state["cafes"], limit=5) if target > 0 else []
        cafe_ids = [cafe["cafe_id"] for cafe in ranked]
        sends = [
            Send(
                "catering",
                {"vendor_ids": state["catering_vendor_ids"]},
            ),
            Send("sponsorship", {"cafe_ids": cafe_ids}),
        ]
        entry = (
            f"supervisor: catering {len(state['catering_vendor_ids'])} vendors, "
            f"sponsorship {len(cafe_ids)} cafes"
        )
        # Command is the handoff: one node chooses both branches and says where to go.
        return Command(goto=sends, update={"cafe_ids": cafe_ids, "log": [entry]})

    def catering_node(payload: dict) -> dict:
        state = catering.invoke(new_event(event_name, "catering", payload["vendor_ids"]))
        # Vendor logs live in each result because the fan-out branches run in parallel.
        # Flatten them in vendor-id order so the parent log reads like a story.
        vendor_logs = []
        results = []
        for result in sorted(state["results"], key=lambda item: item["vendor_id"]):
            vendor_logs.extend(result.get("log", []))
            results.append({key: value for key, value in result.items() if key != "log"})
        return {
            "results": [{"track": "catering", **result} for result in results],
            "log": vendor_logs + state["log"],
        }

    def sponsorship_node(payload: dict) -> dict:
        state = sponsorship.invoke(
            {"cafe_ids": payload["cafe_ids"], "results": [], "log": []}
        )
        return {"results": state["results"], "log": state["log"]}

    def join(state: SupervisorState) -> dict:
        catering_results = [r for r in state["results"] if r["track"] == "catering"]
        sponsor_results = [r for r in state["results"] if r["track"] == "sponsorship"]
        quotes = [
            {
                "vendor_id": result["vendor_id"],
                "price_per_head": result["quote"]["price_per_head"],
                "advance_pct": result["quote"]["advance_pct"],
                "status": result["status"],
            }
            for result in catering_results
            if result["status"] in ELIGIBLE and result.get("quote")
        ]
        catering_shortlist = shortlist(quotes)
        sponsors = sorted(
            [
                result
                for result in sponsor_results
                if result["status"] in {"confirmed", "needs_approval", "interested"}
            ],
            key=lambda result: (-(result.get("committed_inr") or 0), result["cafe_id"]),
        )
        entry = (
            f"join: catering shortlist {len(catering_shortlist)}, "
            f"sponsors {len(sponsors)}"
        )
        return {
            "shortlists": {"catering": catering_shortlist, "sponsorship": sponsors},
            "log": [entry],
        }

    def approve(state: SupervisorState) -> dict:
        answer = interrupt(
            {
                "kind": "event_plan",
                "catering": state["shortlists"]["catering"],
                "sponsorship": state["shortlists"]["sponsorship"],
                "options": ["approve", "reject"],
            }
        )
        decision = answer.get("decision")
        if decision not in ("approve", "reject"):
            raise ValueError(f"decision must be approve or reject, not {decision!r}")
        entries = [f"operator decided: {decision}"]
        if decision == "approve":
            # A low offer that was held for the operator becomes confirmed income here.
            for sponsor in state["shortlists"]["sponsorship"]:
                if sponsor["status"] != "needs_approval" or not sponsor.get("offer_inr"):
                    continue
                cafe = by_id[sponsor["cafe_id"]]
                amount = sponsor["offer_inr"]
                if ledger is not None:
                    ledger.confirm_sponsorship(event, sponsor["cafe_id"], amount)
                agreement = build_agreement(
                    event, cafe, amount, event.get("sponsorship_package", "")
                )
                path = write_agreement(agreement, out_dir)
                sponsor["status"] = "confirmed"
                sponsor["committed_inr"] = amount
                entries.append(f"{sponsor['cafe_id']}: confirmed Rs {amount} on approval ({path})")
        return {
            "decision": decision,
            "status": "approved" if decision == "approve" else "rejected",
            "shortlists": state["shortlists"],
            "log": entries,
        }

    builder = StateGraph(SupervisorState)
    builder.add_node("supervise", supervise)
    builder.add_node("catering", catering_node)
    builder.add_node("sponsorship", sponsorship_node)
    builder.add_node("join", join, defer=True)
    builder.add_node("approve", approve)
    builder.add_edge(START, "supervise")
    builder.add_edge(["catering", "sponsorship"], "join")
    builder.add_edge("join", "approve")
    builder.add_edge("approve", END)
    return builder.compile(checkpointer=checkpointer)
