"""The agentic part: a model chooses an action inside hard, code-side guardrails.

The model never does arithmetic and never enforces a limit. It can inspect the budget and
the quote history, then call exactly one terminal tool: propose a counter, accept, or
escalate. Every number that leaves the tool is checked and clamped here, after the model
speaks. The loop is bounded, so a confused model cannot spin forever.

The graph is a tiny tool loop:

    START -> model -> (tools -> model)* -> finish
                    -> escalate (no tool call, or the step budget is spent)

`ToolNode` runs the tools. The terminal tool writes its decision into the ToolMessage; the
`finish` node reads it back. Read-only tools send the loop back to the model.
"""
import json
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages import convert_to_openai_messages
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src import llm
from src.event_spec import track_budget

MAX_TOOL_STEPS = 4
TERMINAL_ACTIONS = {"counter", "accept", "escalate"}


class NegotiationState(TypedDict):
    messages: Annotated[list, add_messages]
    steps: int              # tool executions, not model calls
    decision: dict | None   # set by finish; the caller acts on it


def _json(data: dict) -> str:
    return json.dumps(data, sort_keys=True)


def build_tools(
    *,
    event: dict,
    track: str,
    vendor_id: str,
    quote: dict,
    history: list[dict],
    ledger=None,
    counters_used: int,
    max_counters: int,
    max_advance_pct: int,
):
    """The five tools, closed over this thread's facts. All arithmetic is here."""
    thread_track = track
    cap_per_head = track_budget(event, thread_track) // event["people"]
    last_price = quote["price_per_head"]
    thread_vendor_id = vendor_id

    @tool
    def budget_headroom(track: str) -> str:
        """How much money is left in a track, and the highest price per head allowed."""
        if track != thread_track:
            return _json({"error": f"this thread is for {thread_track}, not {track}"})
        budget = track_budget(event, thread_track)
        committed = ledger.committed(thread_track) if ledger is not None else 0
        return _json(
            {
                "track": thread_track,
                "budget_inr": budget,
                "committed_inr": committed,
                "remaining_inr": budget - committed,
                "cap_per_head": cap_per_head,
            }
        )

    @tool
    def quote_history(vendor_id: str) -> str:
        """Every quote this vendor has given so far, oldest first."""
        if vendor_id != thread_vendor_id:
            return _json({"error": f"unknown vendor {vendor_id!r}"})
        return _json({"vendor_id": vendor_id, "quotes": history})

    @tool
    def propose_counter(price_per_head: int, advance_pct: int) -> str:
        """Offer a counter price per head and advance percentage. Terminal: ends this round."""
        if counters_used >= max_counters:
            return _json(
                {
                    "error": f"no counter offers left (max {max_counters}); accept or escalate",
                    "terminal": False,
                }
            )
        if price_per_head <= 0 or not 0 <= advance_pct <= 100:
            return _json(
                {
                    "error": "price must be positive and advance between 0 and 100",
                    "terminal": False,
                }
            )
        # The guardrails, in code. The model may ask for anything; this is what leaves.
        price = min(price_per_head, cap_per_head, last_price)
        # Never offer a bigger advance than the vendor asked for, or than the limit.
        vendor_advance = quote.get("advance_pct")
        advance_cap = max_advance_pct if vendor_advance is None else min(max_advance_pct, vendor_advance)
        advance = min(advance_pct, advance_cap)
        return _json(
            {
                "action": "counter",
                "price_per_head": price,
                "advance_pct": advance,
                "requested": {"price_per_head": price_per_head, "advance_pct": advance_pct},
                "clamped": price != price_per_head or advance != advance_pct,
                "cap_per_head": cap_per_head,
                "terminal": True,
            }
        )

    @tool
    def accept_quote() -> str:
        """Accept the vendor's latest quote. Terminal."""
        return _json({"action": "accept", "quote": quote, "terminal": True})

    @tool
    def escalate(reason: str) -> str:
        """Hand the decision to the operator, with a short reason. Terminal."""
        return _json({"action": "escalate", "reason": reason.strip() or "unspecified", "terminal": True})

    return [budget_headroom, quote_history, propose_counter, accept_quote, escalate]


def _terminal_decision(messages: list) -> dict | None:
    """The newest ToolMessage that carries a terminal decision, if any."""
    for message in reversed(messages):
        if not isinstance(message, ToolMessage):
            continue
        try:
            data = json.loads(message.content)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data.get("terminal") and data.get("action") in TERMINAL_ACTIONS:
            return data
    return None


def build_negotiator_graph(tools: list, client=None):
    """Compile the bounded tool loop. One compiled graph per negotiation round."""
    openai_tools = [convert_to_openai_tool(item) for item in tools]
    tool_node = ToolNode(tools)

    def model(state: NegotiationState) -> dict:
        message = llm.chat_tools(
            "negotiator",
            convert_to_openai_messages(state["messages"]),
            openai_tools,
            client=client,
        )
        calls = []
        for call in message.tool_calls or []:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError as error:
                raise ValueError(f"the model sent invalid tool arguments: {call.function.arguments!r}") from error
            calls.append({"name": call.function.name, "args": arguments, "id": call.id})
        return {"messages": [AIMessage(content=message.content or "", tool_calls=calls)]}

    def tools_with_budget(state: NegotiationState) -> dict:
        update = tool_node.invoke(state)
        return {**update, "steps": state.get("steps", 0) + 1}

    def finish(state: NegotiationState) -> dict:
        return {"decision": _terminal_decision(state["messages"])}

    def no_decision(state: NegotiationState) -> dict:
        return {"decision": {"action": "escalate", "reason": "no_decision"}}

    def after_model(state: NegotiationState) -> str:
        last = state["messages"][-1]
        # A model that writes prose instead of choosing an action has not decided.
        return "tools" if getattr(last, "tool_calls", None) else "escalate"

    def after_tools(state: NegotiationState) -> str:
        if _terminal_decision(state["messages"]) is not None:
            return "finish"
        if state.get("steps", 0) >= MAX_TOOL_STEPS:
            return "escalate"
        return "model"

    builder = StateGraph(NegotiationState)
    builder.add_node("model", model)
    builder.add_node("tools", tools_with_budget)
    builder.add_node("finish", finish)
    builder.add_node("escalate", no_decision)
    builder.add_edge(START, "model")
    builder.add_conditional_edges(
        "model", after_model, {"tools": "tools", "escalate": "escalate"}
    )
    builder.add_conditional_edges(
        "tools", after_tools, {"model": "model", "finish": "finish", "escalate": "escalate"}
    )
    builder.add_edge("finish", END)
    builder.add_edge("escalate", END)
    return builder.compile()


def system_prompt(
    event: dict,
    track: str,
    vendor_id: str,
    quote: dict,
    cap_per_head: int,
    max_advance_pct: int,
    counters_used: int,
    max_counters: int,
) -> str:
    advance = quote.get("advance_pct")
    advance_text = f"{advance}%" if advance is not None else "not stated"
    return f"""You are the organiser's procurement negotiator for {event['name']}.
Vendor: {vendor_id}.
Their latest quote: Rs {quote['price_per_head']} per head, advance {advance_text}.
The {track} budget is Rs {track_budget(event, track)} for {event['people']} people, so the
highest price per head we may pay is Rs {cap_per_head}.
The highest advance we may offer is {max_advance_pct}%.
Counter offers already sent: {counters_used} of {max_counters}.

Use the tools to inspect the budget or the quote history if you need to. Then choose one:
- If the quote is within both limits, call accept_quote.
- If it is over a limit and you have a counter left, call propose_counter with your best
  price and advance. The code will clamp anything unsafe.
- If you have no counter left, call escalate with a short reason.
Never calculate a total yourself. Do not write prose; call a tool."""


def negotiate(
    *,
    event: dict,
    track: str,
    vendor_id: str,
    quote: dict,
    history: list[dict],
    ledger=None,
    counters_used: int = 0,
    max_counters: int | None = None,
    max_advance_pct: int | None = None,
    client=None,
) -> dict:
    """Run one negotiation round and return the decision dict."""
    rules = event.get("standing_rulings", {})
    if max_counters is None:
        max_counters = rules.get("max_renegotiations_per_thread", 1)
    if max_advance_pct is None:
        max_advance_pct = rules.get("max_advance_pct", 100)
    cap_per_head = track_budget(event, track) // event["people"]

    tools = build_tools(
        event=event,
        track=track,
        vendor_id=vendor_id,
        quote=quote,
        history=history,
        ledger=ledger,
        counters_used=counters_used,
        max_counters=max_counters,
        max_advance_pct=max_advance_pct,
    )
    graph = build_negotiator_graph(tools, client=client)
    state = graph.invoke(
        {
            "messages": [
                SystemMessage(
                    content=system_prompt(
                        event, track, vendor_id, quote, cap_per_head,
                        max_advance_pct, counters_used, max_counters,
                    )
                ),
                HumanMessage(content="Decide now: accept_quote, propose_counter or escalate."),
            ],
            "steps": 0,
            "decision": None,
        }
    )
    return state.get("decision") or {"action": "escalate", "reason": "no_decision"}


def negotiator_for(
    event: dict,
    track: str,
    *,
    ledger=None,
    client=None,
    max_advance_pct: int | None = None,
    max_counters: int | None = None,
):
    """Adapt `negotiate` to the small callable the thread graph expects."""

    def decide(vendor_id: str, quote: dict, history: list[dict], counters_used: int) -> dict:
        return negotiate(
            event=event,
            track=track,
            vendor_id=vendor_id,
            quote=quote,
            history=history,
            ledger=ledger,
            counters_used=counters_used,
            max_counters=max_counters,
            max_advance_pct=max_advance_pct,
            client=client,
        )

    return decide
