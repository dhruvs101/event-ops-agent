"""The LangGraph loop behind the Agent workspace.

The operator is deliberately a small graph rather than a free-running model:

    plan -> execute -> observe -> (execute | respond)

`plan` decomposes one instruction into an ordered list of allowed tools. `execute`
runs exactly one tool at a time. `observe` reads that result and decides whether the
plan has more steps, which is what lets one sentence set an objective, discover two
tracks and start outreach without inventing a fake contact. Money, capacity and
approval rules stay inside the tools.
"""
from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.operator import Intent, _inr


class OperatorState(TypedDict, total=False):
    instruction: str
    intents: list[Intent]
    messages: list[str]
    index: int
    message: str


def describe_intent(intent: Intent) -> str:
    """A plain-language decision for the activity feed, not a raw tool name."""
    params = intent.params or {}
    amount = params.get("amount_inr")
    stalls = params.get("stalls")
    count = params.get("count")
    if intent.name in {"set_objective", "update_objective"}:
        bits = []
        if amount is not None:
            bits.append(_inr(amount))
        if stalls:
            bits.append(f"{stalls} stall(s)")
        return "Set the sponsorship objective" + (f" to {', '.join(bits)}" if bits else "")
    if intent.name == "discover_cafes":
        return f"Find {params.get('limit') or 5} cafe sponsor(s)"
    if intent.name == "discover_vendors":
        return f"Find {params.get('limit') or 3} catering vendor(s)"
    if intent.name == "contact_cafe":
        if params.get("contact_id"):
            return f"Prepare simulated outreach to {params['contact_id']}"
        return f"Prepare simulated outreach to {count or 1} discovered cafe(s)"
    if intent.name == "contact_vendor":
        if params.get("contact_id"):
            return f"Prepare simulated catering enquiry to {params['contact_id']}"
        return f"Prepare simulated catering enquiries to {count or 1} discovered vendor(s)"
    if intent.name == "send_message":
        target = params.get("contact_id") or params.get("kind") or "the contact"
        return f"Store a simulated message to {target}"
    if intent.name == "check_replies":
        return "Read simulated replies"
    if intent.name == "allocate_sponsor":
        return "Reserve an allocation for approval"
    if intent.name == "approve":
        return "Apply the approved proposal"
    if intent.name == "reject":
        return "Reject the pending proposal"
    if intent.name == "request_changes":
        return "Draft a revised plan"
    if intent.name == "schedule_meeting":
        return "Propose a simulated meeting for approval"
    return intent.name.replace("_", " ").capitalize()


def build_operator_graph(agent):
    """Compile the plan/execute/observe loop for one OperatorAgent."""

    def plan(state: OperatorState) -> dict[str, Any]:
        instruction = state.get("instruction", "")
        intents = agent.interpret(instruction)
        agent._emit(
            "plan_created",
            instruction=instruction,
            steps=[describe_intent(intent) for intent in intents],
            tools=[intent.name for intent in intents],
        )
        return {
            "intents": intents,
            "messages": [],
            "index": 0,
            "message": "",
        }

    def execute(state: OperatorState) -> dict[str, Any]:
        intents = state.get("intents") or []
        index = int(state.get("index", 0))
        if index >= len(intents):
            return {}
        intent = intents[index]
        agent._emit(
            "node_started",
            tool=intent.name,
            source=intent.source,
            args=intent.params,
        )
        agent._emit(
            "decision_selected",
            step=index + 1,
            total=len(intents),
            decision=describe_intent(intent),
            tool=intent.name,
            source=intent.source,
        )
        message = agent.execute(intent)
        agent._emit(
            "node_completed",
            tool=intent.name,
            ok=bool(agent.context.tool_calls)
            and agent.context.tool_calls[-1].get("ok", True),
        )
        messages = list(state.get("messages") or [])
        messages.append(message)
        return {"messages": messages, "index": index + 1}

    def observe(state: OperatorState) -> dict[str, Any]:
        intents = state.get("intents") or []
        index = int(state.get("index", 0))
        agent._emit(
            "plan_observed",
            completed=index,
            remaining=max(0, len(intents) - index),
        )
        return {}

    def respond(state: OperatorState) -> dict[str, Any]:
        message = "\n\n".join(
            part for part in (state.get("messages") or []) if part
        )
        agent._emit(
            "plan_completed",
            steps=len(state.get("intents") or []),
            status=agent.context.status,
        )
        return {"message": message}

    builder = StateGraph(OperatorState)
    builder.add_node("plan", plan)
    builder.add_node("execute", execute)
    builder.add_node("observe", observe)
    builder.add_node("respond", respond)
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "execute")
    builder.add_edge("execute", "observe")
    builder.add_conditional_edges(
        "observe",
        lambda state: "execute"
        if int(state.get("index", 0)) < len(state.get("intents") or [])
        else "respond",
        {"execute": "execute", "respond": "respond"},
    )
    builder.add_edge("respond", END)
    return builder.compile()


__all__ = ["OperatorState", "build_operator_graph", "describe_intent"]
