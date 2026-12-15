"""The V2 agent workspace for the Streamlit page.

The workspace is the default experience. It keeps one persistent `OperatorAgent`
in the session, puts the conversation in the centre, shows contacts on the left and
live activity on the right, and keeps the fuller plan, finance and meeting views
one tab away. The guided demo remains available from the sidebar.

Everything here is simulated. There is no email, calendar, payment or real
counterparty behind any control.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
from html import escape
from pathlib import Path

import streamlit as st

from src import llm, observability
from src import replay as replay_scenarios
from src.event_spec import load_event, track_budget
from src.operator import EventContext, OperatorAgent

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "spec" / "event.json"
AREAS = ["north", "south", "east", "west", "central"]
CONTACT_ICONS = {
    "discovered": "·",
    "contacted": "→",
    "interested": "●",
    "tentative": "◷",
    "reserved": "▣",
    "confirmed": "✓",
    "meeting_requested": "◷",
    "meeting_scheduled": "▣",
    "declined": "×",
    "withdrawn": "×",
}
NEXT_ACTION_LABELS = {
    "find_more_sponsors": "find more sponsors",
    "fill_remaining_slots": "fill the remaining stalls",
    "ask_keep_sourcing_or_stop": "decide whether to keep sourcing or stop",
    "ask_raise_value_or_revise_target": "raise the offer value or revise the target",
}
INTENT_LABELS = {
    "set_objective": "set objective",
    "update_objective": "set objective",
    "discover_cafes": "find cafes",
    "discover_vendors": "find caterers",
    "contact_cafe": "contact cafes",
    "contact_vendor": "contact caterers",
    "send_message": "message",
    "check_replies": "check replies",
    "get_conversation": "read conversation",
    "schedule_meeting": "propose meeting",
    "allocate_sponsor": "reserve allocation",
    "request_changes": "revise plan",
    "reject": "reject",
    "approve": "approve",
    "get_status": "status",
    "list_contacts": "list contacts",
    "cancel": "cancel",
    "retry_last": "retry",
    "help": "help",
    "clarify": "clarify",
}

EVENT_ICONS = {
    "task_started": "▶",
    "node_started": "→",
    "tool_requested": "·",
    "tool_completed": "✓",
    "message_sent": "✉",
    "message_received": "↩",
    "counterparty_waiting": "◷",
    "decision_selected": "◆",
    "plan_created": "◆",
    "plan_observed": "·",
    "plan_completed": "■",
    "constraint_updated": "⚙",
    "approval_requested": "!",
    "plan_revised": "↻",
    "ledger_updated": "₹",
    "meeting_proposed": "▣",
    "meeting_confirmed": "✓",
    "task_completed": "■",
}


# --------------------------------------------------------------------------- helpers


def rupees(amount) -> str:
    try:
        value = int(amount or 0)
    except (TypeError, ValueError):
        return "Rs —"
    return f"Rs {value:,}"


def status_label(context: EventContext) -> str:
    if context.pending is not None:
        return "Waiting for your approval"
    if context.status in {"awaiting_approval"}:
        return "Waiting for your approval"
    if context.status in {"approved", "committed"}:
        return "Plan approved"
    if context.status in {"intake"}:
        return "Ready for a brief"
    return "Working the plan"


def make_workspace_event(
    spec: dict,
    *,
    name,
    event_date,
    people,
    budget,
    target,
    floor,
    stalls,
    area,
    package,
    share_pct=0.55,
) -> tuple[dict, list[str]]:
    """Build one validated event brief for the workspace. Pure and testable."""
    errors: list[str] = []
    name = (name or "").strip()
    if not name:
        errors.append("Give the event a name.")
    if len(name) > 80:
        errors.append("Keep the event name under 80 characters.")
    try:
        people = int(people)
        budget = int(budget)
        target = int(target)
        floor = int(floor)
        stalls = int(stalls)
    except (TypeError, ValueError):
        errors.append("Guests, money and stall count must be whole numbers.")
        return {}, errors
    if people < 1:
        errors.append("The event needs at least one guest.")
    if budget < 1000:
        errors.append("The total budget must be at least Rs 1,000.")
    if target < 0:
        errors.append("The sponsorship target cannot be negative.")
    if floor < 0:
        errors.append("The minimum offer cannot be negative.")
    if floor > target and target > 0:
        errors.append("The minimum offer cannot be higher than the sponsorship target.")
    if not 1 <= stalls <= 10:
        errors.append("Use between 1 and 10 stall slots.")
    share = round(float(share_pct) / 100, 2)
    reserve = 0.15
    decor = round(1.0 - share - reserve, 2)
    if decor < 0:
        errors.append("The catering share is too high to leave room for decor and reserve.")
    if errors:
        return {}, errors

    event = copy.deepcopy(dict(spec))
    event.update(
        {
            "name": name,
            "people": people,
            "budget_inr": budget,
            "date": event_date.isoformat() if hasattr(event_date, "isoformat") else str(event_date),
            "area": area,
            "sponsorship_target_inr": target,
            "sponsorship_required_stalls": stalls,
            "sponsorship_allocation_mode": "flexible",
            "sponsorship_min_inr": floor,
            "sponsorship_package": (package or "").strip()
            or "stall placement, event promotion and logo visibility",
            "audience_interests": ["students", "technology", "career"],
            "budget_shares": {
                "catering": share,
                "decor_goodies": decor,
                "reserve": reserve,
            },
        }
    )
    if track_budget(event, "catering") < event["people"]:
        errors.append(
            "The catering budget is too small: leave at least Rs 1 per guest for catering."
        )
    return ({} if errors else event), errors


def format_event(event: dict) -> str:
    """One short, human-readable line for a streamed execution event."""
    kind = event.get("event", "event")
    icon = EVENT_ICONS.get(kind, "·")
    day = event.get("day", 0)
    prefix = f"**Day {day}** " if day is not None else ""
    if kind == "task_started":
        return f"{icon} {prefix}Agent started: {event.get('instruction', '')}"
    if kind == "plan_created":
        steps = event.get("steps") or []
        return f"{icon} {prefix}Plan: " + " → ".join(steps) if steps else (
            f"{icon} {prefix}Plan created"
        )
    if kind == "decision_selected":
        return (
            f"{icon} {prefix}Decision {event.get('step', '?')}/{event.get('total', '?')}: "
            f"{event.get('decision', event.get('tool', 'step'))}"
        )
    if kind == "plan_observed":
        return (
            f"{icon} {prefix}Observed result, "
            f"{event.get('remaining', 0)} step(s) remaining"
        )
    if kind == "plan_completed":
        return f"{icon} {prefix}Plan complete ({event.get('steps', 0)} step(s))"
    if kind == "node_started":
        return f"{icon} {prefix}Running `{event.get('tool')}`"
    if kind == "tool_requested":
        args = event.get("args") or {}
        detail = ", ".join(f"{key}={value}" for key, value in list(args.items())[:3])
        return f"{icon} {prefix}Tool `{event.get('tool')}` requested" + (
            f" ({detail})" if detail else ""
        )
    if kind == "tool_completed":
        mark = "✓" if event.get("ok", True) else "×"
        return f"{mark} {prefix}`{event.get('tool')}` finished"
    if kind == "message_sent":
        return f"{icon} {prefix}Simulated message stored for {event.get('name', 'the contact')}"
    if kind == "message_received":
        text = str(event.get("text", ""))
        if len(text) > 160:
            text = text[:157] + "..."
        return f"{icon} {prefix}{event.get('name', 'Contact')} replied ({event.get('act')}): {text}"
    if kind == "counterparty_waiting":
        return f"{icon} {prefix}{event.get('name', 'Contact')}: {event.get('reason', 'waiting')}"
    if kind == "constraint_updated":
        after = event.get("after") or {}
        return (
            f"{icon} {prefix}Objective updated: {rupees(after.get('target_inr'))} "
            f"across {after.get('required_stalls')} stall(s), "
            f"{after.get('allocation_mode')} allocation"
        )
    if kind == "approval_requested":
        approval = event.get("approval") or {}
        return f"{icon} {prefix}Approval needed: {approval.get('summary', 'review the proposal')}"
    if kind == "plan_revised":
        changes = "; ".join(event.get("changes") or [])
        return f"{icon} {prefix}Plan v{event.get('version')} revised: {changes or event.get('reason', '')}"
    if kind == "ledger_updated":
        return (
            f"{icon} {prefix}Money: confirmed {rupees(event.get('confirmed_inr'))}, "
            f"tentative {rupees(event.get('tentative_inr'))}"
        )
    if kind == "meeting_proposed":
        return f"{icon} {prefix}Meeting proposed, awaiting approval"
    if kind == "meeting_confirmed":
        meeting = event.get("meeting") or {}
        return f"{icon} {prefix}Meeting confirmed for day {meeting.get('day', '?')} (simulated)"
    if kind == "task_completed":
        return f"{icon} {prefix}Finished: {event.get('status', 'done')}"
    return f"{icon} {prefix}{kind.replace('_', ' ')}"


def summarise_result(result) -> str:
    """A compact, safe result summary for the activity feed."""
    if not isinstance(result, dict):
        return str(result)[:180]
    for key in (
        "error",
        "contacted",
        "replies",
        "approval",
        "objective",
        "confirmed",
        "changes",
        "meeting",
        "released",
    ):
        if key not in result:
            continue
        value = result[key]
        if isinstance(value, list):
            return f"{key}: {len(value)} item(s)"
        if isinstance(value, dict):
            return f"{key}: {json.dumps(value, default=str)[:180]}"
        return f"{key}: {str(value)[:180]}"
    if result:
        return json.dumps(result, default=str)[:180]
    return "done"


def safe_json(value) -> str:
    return json.dumps(value, indent=2, default=str, ensure_ascii=False)


def bubble_html(role: str, name: str, body: str, *, day=None, subject="") -> str:
    side = "agent" if role == "agent" else "vendor"
    label = "You" if role == "agent" else name
    day_tag = f'<span class="day-tag">day {day}</span>' if day is not None else ""
    subject_tag = (
        f'<div class="bubble-note">{escape(subject)}</div>' if subject else ""
    )
    return (
        f'<div class="chat {side}"><div class="bubble-wrap">'
        f'<div class="who">{escape(label)} {day_tag}</div>'
        f'<div class="bubble">{escape(body).replace(chr(10), "<br>")}</div>'
        f"{subject_tag}</div></div>"
    )


# --------------------------------------------------------------------------- intake


def render_intake(live_mode: bool) -> None:
    spec = load_event(str(SPEC_PATH))
    st.markdown(
        """
        <div class="hero guided-hero">
          <div class="hero-kicker">EVENT OPS · AGENT WORKSPACE</div>
          <div class="hero-title">One chat. The whole event operation.</div>
          <div class="hero-text">
            Give the agent an event brief, then keep talking. It discovers cafes, starts
            simulated conversations, keeps each thread, records tentative offers and
            pauses for your approval before any money is confirmed or meeting is booked.
          </div>
          <div class="hero-badges">
            <span>Persistent operator</span>
            <span>Simulated counterparties</span>
            <span>Approval-gated money</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    start, replay = st.columns([1.45, 1], gap="large")
    with start:
        st.markdown("#### Tell the agent what you want")
        st.caption(
            "Describe the outcome in your own words. The agent will set the objective, "
            "find candidates and keep every follow-up in one conversation."
        )
        brief = st.text_area(
            "Brief",
            key="ws-brief",
            height=120,
            label_visibility="collapsed",
            placeholder=(
                "e.g. I am running a two-day campus fest for 500 students. I need "
                "Rs 50,000 total sponsorship through three stalls. Find cafes and local "
                "brands, and do not confirm anyone without my approval."
            ),
        )
        if st.button("Start from this brief", type="primary", key="ws-start-brief"):
            start_default_workspace(live_mode)
            if brief.strip():
                st.session_state.ws_prompt = brief.strip()
            st.rerun()
        st.caption(
            "Defaults: Campus Fest, 500 guests, Rs 2,00,000 total budget, "
            "Rs 50,000 sponsorship across 3 stalls, Rs 10,000 minimum offer."
        )
    with replay:
        st.markdown("#### Seeded replay")
        st.caption(
            "The fixed Campus Fest scenario runs offline: three cautious cafes, 27 "
            "instructions, Rs 50,000 confirmed across three stalls. It always produces "
            "the same conversation, events and money."
        )
        if st.button("Open the Campus Fest replay", key="ws-open-replay"):
            start_seeded_replay()
            st.rerun()

    st.markdown("#### Or set a precise event brief")
    with st.form("ws-intake"):
        left, right = st.columns(2)
        with left:
            name = st.text_input("Event name", value="Campus Fest")
            event_date = st.date_input("Date", value=dt.date.fromisoformat(spec["date"]))
            people = st.number_input("Guests", min_value=1, max_value=5000, value=500, step=5)
            area = st.selectbox("Area", AREAS, index=AREAS.index("north"))
        with right:
            budget = st.number_input(
                "Total budget (Rs)", min_value=1000, max_value=10_000_000, value=200000, step=1000
            )
            target = st.number_input(
                "Sponsorship target (Rs)",
                min_value=0,
                max_value=10_000_000,
                value=50000,
                step=500,
            )
            stalls = st.number_input("Stall slots", min_value=1, max_value=10, value=3, step=1)
            floor = st.number_input(
                "Minimum offer (Rs)", min_value=0, max_value=10_000_000, value=10000, step=500
            )
        package = st.text_input(
            "Package",
            value="stall placement, event promotion and logo visibility",
        )
        share = st.slider("Catering share of the total budget (%)", 30, 70, 55, 5)
        st.caption(
            "The sponsorship target is one total across all stalls. It is not multiplied "
            "by the stall count. Every message, reply and day is simulated."
        )
        submitted = st.form_submit_button("Open the agent workspace", type="primary")

    if submitted:
        event, errors = make_workspace_event(
            spec,
            name=name,
            event_date=event_date,
            people=people,
            budget=budget,
            target=target,
            floor=floor,
            stalls=stalls,
            area=area,
            package=package,
            share_pct=share,
        )
        if errors:
            for error in errors:
                st.error(error)
            return
        start_workspace(event, live_mode)
        st.rerun()


def start_workspace(event: dict, live_mode: bool) -> OperatorAgent:
    """Create the persistent operator for one event and seed a welcome message."""
    context = EventContext.from_event(event)
    context.say(
        "assistant",
        (
            "Workspace ready for "
            f"{event.get('name', 'the event')}. The sponsorship objective is "
            f"{rupees(context.plan.objective.target_inr)} across "
            f"{context.plan.objective.required_stalls} stall(s). "
            "I can find cafes or vendors, start a simulated conversation, check replies, "
            "record tentative offers, propose an allocation or meeting, and revise the plan. "
            "Nothing is confirmed without your approval."
        ),
    )
    client = None
    if live_mode:
        try:
            client = llm.get_client()
        except Exception:  # noqa: BLE001 - live mode is optional
            client = None
    agent = OperatorAgent(context, client=client)
    st.session_state.ws_agent = agent
    st.session_state.ws_live = bool(live_mode and client is not None)
    st.session_state.ws_events = []
    return agent


def start_default_workspace(live_mode: bool = False) -> OperatorAgent:
    """Open the workspace immediately with the Campus Fest defaults.

    The chat-first intake uses this so a visitor can start with a sentence instead of
    filling in a form. The precise form remains available below it.
    """
    spec = load_event(str(SPEC_PATH))
    event, errors = make_workspace_event(
        spec,
        name="Campus Fest",
        event_date=dt.date.fromisoformat(spec["date"]),
        people=500,
        budget=200000,
        target=50000,
        floor=10000,
        stalls=3,
        area="north",
        package="stall placement, event promotion and logo visibility",
        share_pct=55,
    )
    if errors:
        raise ValueError("; ".join(errors))
    return start_workspace(event, live_mode)


def start_seeded_replay(scenario=None):
    """Open the workspace on a fully seeded, deterministic replay."""
    run = replay_scenarios.run_scenario(scenario)
    st.session_state.ws_agent = run.agent
    st.session_state.ws_live = False
    st.session_state.ws_events = list(run.events[-12:])
    st.session_state.ws_replay = {
        "scenario": run.scenario.key,
        "title": run.scenario.title,
        "matches_expected": run.matches_expected(),
        "summary": run.summary,
        "events": len(run.events),
    }
    return run


def reset_workspace() -> None:
    st.session_state.ws_agent = None
    st.session_state.ws_events = []
    st.session_state.pop("ws_prompt", None)
    st.session_state.pop("ws_replay", None)


# --------------------------------------------------------------------------- page


def render(live_mode: bool) -> None:
    agent = st.session_state.get("ws_agent")
    if agent is None:
        render_intake(live_mode)
        return

    context = agent.context
    inject_css()
    pending_prompt = st.session_state.pop("ws_prompt", None)
    if pending_prompt:
        run_instruction(agent, pending_prompt)
    render_header(context)
    replay_info = st.session_state.get("ws_replay")
    if replay_info:
        expected = "matches the seeded outcome" if replay_info.get("matches_expected") else "differs from the seeded outcome"
        st.caption(
            f"Seeded replay · {replay_info.get('title')} · {expected} · "
            f"{replay_info.get('events')} recorded events"
        )
    if st.button("New event", key="ws-new-event"):
        reset_workspace()
        st.rerun()

    tabs = st.tabs(
        [
            "Agent",
            f"Contacts ({len(context.contacts)})",
            "Activity",
            "Plans & approvals",
            "Finance",
            "Meetings",
        ]
    )
    with tabs[0]:
        render_agent_tab(agent)
    with tabs[1]:
        render_contacts_tab(agent)
    with tabs[2]:
        render_activity_tab(agent)
    with tabs[3]:
        render_plans_tab(agent)
    with tabs[4]:
        render_finance_tab(context)
    with tabs[5]:
        render_meetings_tab(context)


def render_header(context: EventContext) -> None:
    event = context.event
    summary = context.plan.summary()
    st.markdown(
        f"""
        <div class="statusline active">
          <span class="dot"></span><b>{escape(status_label(context))}</b>
          <span class="muted">| {escape(event.get('name', 'Event'))} | day {context.day} |
          simulated end to end</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    columns = st.columns(6)
    columns[0].metric("Guests", f"{int(event.get('people', 0)):,}")
    columns[1].metric("Target", rupees(summary.target_inr))
    columns[2].metric("Confirmed", rupees(summary.confirmed_inr))
    columns[3].metric("Tentative", rupees(summary.tentative_inr))
    columns[4].metric("Shortfall", rupees(summary.shortfall_inr))
    columns[5].metric(
        "Stalls", f"{summary.slots_filled}/{summary.required_stalls}"
    )


def run_instruction(agent: OperatorAgent, instruction: str) -> None:
    """Execute one instruction and stream its events into a status container."""
    events = []
    with st.status(f"Agent working: {instruction[:70]}", expanded=True) as status:
        def on_event(event):
            events.append(event)
            status.write(format_event(event))

        try:
            agent.handle(instruction, on_event=on_event)
        except Exception as error:  # noqa: BLE001 - show the failure, not a traceback
            status.update(label="The agent could not finish that instruction", state="error")
            st.error(f"{error}")
            return
        status.update(label=f"Finished: {status_label(agent.context)}", state="complete")
    st.session_state.ws_events = events


def run_walkthrough(agent: OperatorAgent) -> None:
    """Drive a short recruiter walkthrough and stop at the first approval."""
    context = agent.context

    def step(status, instruction):
        status.write(f"**You:** {instruction}")
        agent.handle(
            instruction,
            on_event=lambda event: status.write(format_event(event)),
        )

    with st.status("Running the Campus Fest walkthrough", expanded=True) as status:
        step(status, "Set a Rs 50,000 target across 3 stalls.")
        step(status, "Find 3 cafes.")
        candidates = sorted(
            (item for item in context.contacts.values() if item.kind == "cafe"),
            key=lambda item: (-item.fit_score, item.name.lower()),
        )
        if not candidates:
            status.update(label="No cafe candidates were found", state="error")
            return
        name = candidates[0].name
        for instruction in (
            f"Contact {name}.",
            "Check replies.",
            f"Tell {name} that 500 students over two days are expected, with stall "
            "placement, event promotion and logo visibility.",
            "Check replies.",
            f"Tell {name} that electricity and furniture are included.",
            "Check replies.",
        ):
            if context.pending is not None:
                break
            step(status, instruction)
        if context.pending is None and any(
            offer.status == "tentative" for offer in context.plan.offers
        ):
            step(status, "Allocate the top offer.")
        label = (
            "Stopped for your approval"
            if context.pending is not None
            else "Walkthrough finished"
        )
        status.update(label=label, state="complete")
    st.session_state.ws_events = list(context.activity[-12:])


def render_agent_tab(agent: OperatorAgent) -> None:
    """The doc's chat-first surface: contacts left, conversation centre, activity right."""
    context = agent.context
    contacts_column, chat_column, context_column = st.columns(
        [1.1, 2.55, 1.45], gap="large"
    )

    with contacts_column:
        render_contacts_rail(agent)

    with chat_column:
        st.markdown("#### Conversation")
        st.caption(
            "One persistent operator. Every instruction builds on the same event, contacts "
            "and money."
        )
        with st.container(height=430, border=False):
            if not context.conversation:
                st.info("Tell the agent what to do next.")
            for message in context.conversation:
                role = "user" if message.get("role") == "user" else "assistant"
                with st.chat_message(role):
                    st.markdown(message.get("text", ""))
                    intents = message.get("intents") or []
                    if intents:
                        names = " → ".join(
                            INTENT_LABELS.get(intent.get("name", ""), intent.get("name", "?"))
                            for intent in intents
                        )
                        st.caption(f"Plan: {names}")

        if context.pending is not None:
            render_inline_approval(agent)

        if st.button(
            "Run the Campus Fest walkthrough",
            key="ws-walkthrough",
            type="primary",
        ):
            run_walkthrough(agent)
            st.rerun()

        st.caption("Quick actions")
        quick = [
            ("Set objective", "Set a Rs 50,000 target across 3 stalls."),
            (
                "Dinner + 50k",
                "two day campus event want dinner and 50k in sponsorships through 3 stalls",
            ),
            ("Find cafes", "Find 3 cafes."),
            ("Message cafes", "Message these cafes."),
            ("Contact caterers", "Contact the caterers."),
        ]
        columns = st.columns(len(quick))
        for index, (label, instruction) in enumerate(quick):
            with columns[index]:
                if st.button(label, key=f"ws-quick-{index}", use_container_width=True):
                    st.session_state.ws_prompt = instruction
                    st.rerun()

        prompt = st.chat_input("Tell your agent what to do next…")
        if prompt:
            st.session_state.ws_prompt = prompt
            st.rerun()

    with context_column:
        render_status_card(context)
        st.markdown("#### Live activity")
        st.caption("Tools and state changes, newest last.")
        render_activity_rows(context.activity[-8:], compact=True)
        render_slot_board(context)


def render_contacts_rail(agent: OperatorAgent) -> None:
    """A compact contact list beside the chat, as in the specification mock-up."""
    context = agent.context
    st.markdown("#### Contacts")
    if not context.contacts:
        st.caption("No contacts yet. Ask the agent to find cafes.")
        return
    contacts = sorted(
        context.contacts.values(),
        key=lambda item: (-item.fit_score, item.name.lower()),
    )
    for contact in contacts:
        icon = CONTACT_ICONS.get(contact.status, "·")
        money = (
            f" · {rupees(contact.offer_inr)}" if contact.offer_inr is not None else ""
        )
        slot = f" · {contact.slot_id}" if contact.slot_id else ""
        st.markdown(
            f"<div class='card' style='padding:10px 12px;margin-bottom:8px;'>"
            f"<div style='font-weight:750;'>{escape(icon)} {escape(contact.name)}</div>"
            f"<div class='muted'>{escape(contact.kind)} · {escape(contact.status)}"
            f"{escape(money)}{escape(slot)}</div></div>",
            unsafe_allow_html=True,
        )


def render_inline_approval(agent: OperatorAgent) -> None:
    """Approve or revise without leaving the conversation."""
    pending = agent.context.pending
    if pending is None:
        return
    st.markdown(
        f'<div class="decision-card"><div class="decision-kicker">APPROVAL NEEDED</div>'
        f'<div class="decision-title">{escape(pending.kind.replace("_", " ").title())}</div>'
        f'<div class="decision-text">{escape(pending.summary)}</div></div>',
        unsafe_allow_html=True,
    )
    with st.expander("What approval changes"):
        st.json(pending.payload)
    left, right = st.columns(2)
    with left:
        if st.button(
            "Approve",
            key="ws-inline-approve",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.ws_prompt = "Approve."
            st.rerun()
    with right:
        with st.form("ws-inline-reject"):
            reason = st.text_input(
                "Reason for changes",
                value="the price is too high",
                label_visibility="collapsed",
            )
            if st.form_submit_button("Request changes", use_container_width=True):
                st.session_state.ws_prompt = f"Reject because {reason.strip()}"
                st.rerun()


def render_slot_board(context: EventContext) -> None:
    """A compact stall board so fill and revenue status stay visible beside the chat."""
    plan = context.plan
    st.markdown("#### Stall board")
    for index, slot in enumerate(plan.slots):
        sponsor = plan.sponsors.get(slot.sponsor_id) if slot.sponsor_id else None
        offer = next(
            (item for item in plan.offers if item.offer_id == slot.offer_id), None
        )
        st.markdown(
            f"<div class='card' style='padding:9px 11px;margin-bottom:6px;'>"
            f"<div class='rank-head'><span class='rank-no'>{index + 1}</span>"
            f"<span class='rank-name'>{escape(slot.slot_id)}</span>"
            f"<span class='score'>{escape(slot.status)}</span></div>"
            f"<div class='muted'>{escape(sponsor.name) if sponsor else 'unassigned'}"
            f" · {rupees(offer.amount_inr) if offer else '—'}</div></div>",
            unsafe_allow_html=True,
        )


def render_status_card(context: EventContext) -> None:
    summary = context.plan.summary()
    st.markdown("#### Event status")
    st.markdown(
        f'<div class="card"><div class="muted">Objective</div>'
        f'<div style="font-size:1.15rem;font-weight:750;">{rupees(summary.target_inr)}</div>'
        f'<div class="chips"><span class="chip blue">{summary.required_stalls} stalls</span>'
        f'<span class="chip">flexible</span></div></div>',
        unsafe_allow_html=True,
    )
    if summary.next_action:
        st.caption(
            "Next: " + NEXT_ACTION_LABELS.get(summary.next_action, summary.next_action)
        )
    if context.pending is not None:
        st.warning(f"Approval needed: {context.pending.summary}")
    else:
        st.caption("Nothing is waiting for approval.")
    with st.expander("Objective constraints"):
        st.write(f"Target: {rupees(summary.target_inr)} total")
        st.write(f"Stall slots: {summary.required_stalls}")
        st.write("Allocation: flexible unless you ask for equal")
        st.write(f"Minimum offer: {rupees(context.plan.objective.min_offer_inr)}")
        st.write(f"Package: {context.event.get('sponsorship_package', '—')}")


def render_activity_rows(rows, *, compact: bool = False) -> None:
    if not rows:
        st.caption("No activity yet.")
        return
    for entry in rows:
        icon = "✓" if entry.get("ok", True) else "×"
        raw_action = str(entry.get("action", "action"))
        action = INTENT_LABELS.get(raw_action, raw_action.replace("_", " "))
        state = entry.get("state", "")
        when = f"day {entry.get('day', 0)}"
        detail = summarise_result(entry.get("result") or {})
        st.markdown(
            f"{icon} **{escape(action)}** "
            f"<span class='muted'>{escape(when)}</span>"
            + (f" <span class='muted'>· {escape(state)}</span>" if state and not compact else ""),
            unsafe_allow_html=True,
        )
        if detail:
            st.caption(detail[:180])


# --------------------------------------------------------------------------- contacts


def render_contacts_tab(agent: OperatorAgent) -> None:
    context = agent.context
    if not context.contacts:
        st.info("No contacts yet. Ask the agent to find cafes or vendors.")
        return
    contacts = sorted(
        context.contacts.values(),
        key=lambda item: (-item.fit_score, item.name.lower()),
    )
    labels = {
        item.contact_id: f"{CONTACT_ICONS.get(item.status, '·')} {item.name} · {item.status}"
        for item in contacts
    }
    selected = st.selectbox(
        "Contact thread",
        [item.contact_id for item in contacts],
        format_func=lambda key: labels[key],
        key="ws-contact",
    )
    contact = context.contacts[selected]
    st.markdown(
        f"#### {escape(contact.name)} "
        f"<span class='chip blue'>{escape(contact.kind)}</span> "
        f"<span class='chip'>{escape(contact.status)}</span>",
        unsafe_allow_html=True,
    )
    meta = [
        f"fit {contact.fit_score}",
        f"offer {rupees(contact.offer_inr)}" if contact.offer_inr else "no offer yet",
        f"slot {contact.slot_id}" if contact.slot_id else "slot unassigned",
    ]
    st.caption(" · ".join(meta))
    if contact.next_action:
        st.caption(f"Next: {contact.next_action}")

    if not contact.messages:
        st.info("No messages yet. The agent can start a simulated conversation.")
    for message in contact.messages:
        role = "agent" if message.get("role") == "agent" else "contact"
        st.markdown(
            bubble_html(
                role,
                contact.name,
                message.get("body", ""),
                day=message.get("day"),
                subject=message.get("subject", ""),
            ),
            unsafe_allow_html=True,
        )

    with st.expander("Simulated counterparty note (not shown in the conversation)"):
        try:
            profile = agent._profile_for(contact)  # noqa: SLF001 - the workspace is the UI
        except Exception:  # noqa: BLE001 - a hand-made contact may have no profile
            st.caption("No simulator profile is attached to this contact yet.")
        else:
            st.write(f"Persona: `{profile.persona}`")
            st.write(f"Private floor: {rupees(profile.floor_inr)}")
            st.write(f"Private ceiling: {rupees(profile.ceiling_inr)}")
            st.caption(
                "These limits stay inside the simulator. The event budget is never passed "
                "to the counterparty."
            )

    st.markdown("#### Continue this thread")
    with st.form(f"ws-send-{contact.contact_id}"):
        body = st.text_area(
            "Simulated message",
            placeholder="e.g. Electricity and furniture are included.",
            height=80,
        )
        if st.form_submit_button("Store simulated message", type="primary"):
            if not body.strip():
                st.error("Write a message first.")
            else:
                st.session_state.ws_prompt = f"Tell {contact.name} that {body.strip()}"
                st.rerun()
    if st.button("Check replies from this contact", key=f"ws-check-{contact.contact_id}"):
        st.session_state.ws_prompt = f"Check replies from {contact.name}."
        st.rerun()


# --------------------------------------------------------------------------- activity


def render_activity_tab(agent: OperatorAgent) -> None:
    context = agent.context
    st.markdown("#### Live activity")
    st.caption(
        "A user-visible feed of tools, state changes, messages and approvals. "
        "No private chain-of-thought is shown."
    )
    failed = [call for call in context.tool_calls if not call.get("ok", True)]
    if failed:
        last = failed[-1]
        recovery = observability.recovery_action(last)
        st.warning(
            f"The last `{last.get('tool')}` step failed: "
            f"{(last.get('result') or {}).get('error', 'unknown error')}"
        )
        st.caption(f"Safe recovery: {recovery['label']}")
        if st.button("Retry the last failed step", key="ws-retry-failed"):
            st.session_state.ws_prompt = "Retry the last step."
            st.rerun()
    if not context.activity:
        st.info("No activity yet.")
        return
    render_activity_rows(list(reversed(context.activity)))
    with st.expander("Tool calls (safe input and result summaries)"):
        if not context.tool_calls:
            st.caption("No tool calls yet.")
        for call in reversed(context.tool_calls):
            st.markdown(
                f"**{escape(str(call.get('tool', 'tool')))}** "
                f"<span class='chip'>{escape(str(call.get('source', 'rules')))}</span> "
                f"{'✓' if call.get('ok', True) else '×'}",
                unsafe_allow_html=True,
            )
            st.code(safe_json({"args": call.get("args", {}), "result": call.get("result", {})}))
    if agent.event_log is not None:
        with st.expander("Execution log summary"):
            st.json(agent.event_log.summary())
    with st.expander("Raw event stream"):
        st.json(context.activity)


# --------------------------------------------------------------------------- plans


def render_plans_tab(agent: OperatorAgent) -> None:
    context = agent.context
    summary = context.plan.summary()
    st.markdown("#### Plans and approvals")
    if context.pending is not None:
        pending = context.pending
        st.markdown(
            f'<div class="decision-card"><div class="decision-kicker">APPROVAL NEEDED</div>'
            f'<div class="decision-title">{escape(pending.kind.replace("_", " ").title())}</div>'
            f'<div class="decision-text">{escape(pending.summary)}</div></div>',
            unsafe_allow_html=True,
        )
        with st.expander("What approval changes"):
            st.json(pending.payload)
        left, right = st.columns(2)
        with left:
            if st.button("Approve", key="ws-approve", type="primary", use_container_width=True):
                st.session_state.ws_prompt = "Approve."
                st.rerun()
        with right:
            with st.form("ws-reject"):
                reason = st.text_input("Reason for changes", value="the price is too high")
                if st.form_submit_button("Request changes", use_container_width=True):
                    st.session_state.ws_prompt = f"Reject because {reason.strip()}"
                    st.rerun()
    else:
        st.caption("No approval is pending. The agent can propose one when it matters.")

    st.markdown("#### Adjust the objective")
    with st.form("ws-objective"):
        left, right = st.columns(2)
        with left:
            target = st.number_input(
                "Total target (Rs)",
                min_value=0,
                max_value=10_000_000,
                value=int(context.plan.objective.target_inr),
                step=500,
            )
        with right:
            stalls = st.number_input(
                "Stall slots",
                min_value=1,
                max_value=10,
                value=int(context.plan.objective.required_stalls),
                step=1,
            )
        if st.form_submit_button("Update objective"):
            st.session_state.ws_prompt = (
                f"Set a Rs {int(target)} target across {int(stalls)} stalls."
            )
            st.rerun()

    st.markdown("#### Plan versions")
    if context.review is None:
        st.caption("No revision has been requested yet.")
    else:
        for row in reversed(context.review.change_log()):
            st.markdown(
                f"**v{row['version']}** <span class='chip'>{escape(row['status'])}</span> "
                f"<span class='muted'>{escape(row.get('reason', ''))}</span>",
                unsafe_allow_html=True,
            )
            if row.get("changes"):
                st.caption("; ".join(row["changes"]))
    st.caption(
        f"Current money: confirmed {rupees(summary.confirmed_inr)}, "
        f"tentative {rupees(summary.tentative_inr)}, shortfall {rupees(summary.shortfall_inr)}."
    )


# --------------------------------------------------------------------------- finance


def render_finance_tab(context: EventContext) -> None:
    plan = context.plan
    summary = plan.summary()
    st.markdown("#### Event finance")
    st.caption(
        "Potential, tentative, approved and confirmed money are separate. Only confirmed "
        "contributions reduce the shortfall."
    )
    columns = st.columns(5)
    columns[0].metric("Target", rupees(summary.target_inr))
    columns[1].metric("Confirmed", rupees(summary.confirmed_inr))
    columns[2].metric("Tentative", rupees(summary.tentative_inr))
    columns[3].metric("Approved", rupees(summary.approved_inr))
    columns[4].metric("Potential", rupees(summary.potential_inr))
    fraction = 0.0 if not summary.target_inr else min(1.0, summary.confirmed_inr / summary.target_inr)
    st.progress(fraction, text=f"Confirmed {rupees(summary.confirmed_inr)} of {rupees(summary.target_inr)}")
    st.caption(
        f"Shortfall {rupees(summary.shortfall_inr)} · stalls filled "
        f"{summary.slots_filled}/{summary.required_stalls} · "
        f"{summary.slots_open} open · {summary.slots_reserved} reserved"
    )

    st.markdown("#### Stall slots")
    slot_columns = st.columns(max(1, len(plan.slots)))
    for index, slot in enumerate(plan.slots):
        with slot_columns[index % len(slot_columns)]:
            sponsor = plan.sponsors.get(slot.sponsor_id) if slot.sponsor_id else None
            offer = next((item for item in plan.offers if item.offer_id == slot.offer_id), None)
            st.markdown(
                f"<div class='card'><div class='rank-head'>"
                f"<span class='rank-no'>{index + 1}</span>"
                f"<span class='rank-name'>{escape(slot.slot_id)}</span>"
                f"<span class='score'>{escape(slot.status)}</span></div>"
                f"<div class='chips'><span class='chip blue'>{escape(slot.package_type)}</span>"
                f"<span class='chip'>min {rupees(slot.min_inr)}</span></div>"
                f"<div class='muted'>{escape(sponsor.name) if sponsor else 'unassigned'}</div>"
                f"<div style='font-weight:750;'>{rupees(offer.amount_inr) if offer else '—'}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("#### Offers")
    if not plan.offers:
        st.caption("No offers recorded yet.")
    else:
        rows = []
        for offer in plan.offers:
            sponsor = plan.sponsors.get(offer.sponsor_id)
            rows.append(
                {
                    "offer": offer.offer_id,
                    "sponsor": sponsor.name if sponsor else offer.sponsor_id,
                    "amount": rupees(offer.amount_inr),
                    "status": offer.status,
                    "version": offer.version,
                    "deliverables": ", ".join(offer.deliverables) or "—",
                    "conditions": ", ".join(offer.conditions) or "—",
                }
            )
        st.table(rows)

    st.markdown("#### Allocations")
    if not plan.allocations:
        st.caption("No allocations yet.")
    else:
        st.table(
            [
                {
                    "allocation": item.allocation_id,
                    "slot": item.slot_id,
                    "offer": item.offer_id,
                    "amount": rupees(item.amount_inr),
                    "status": item.status,
                }
                for item in plan.allocations
            ]
        )

    with st.expander("Objective and plan history"):
        st.write(
            {
                "target_inr": plan.objective.target_inr,
                "required_stalls": plan.objective.required_stalls,
                "allocation_mode": plan.objective.allocation_mode,
                "min_offer_inr": plan.objective.min_offer_inr,
                "package": context.event.get("sponsorship_package", ""),
            }
        )
        st.json(plan.history)
    st.caption(
        "Purchase orders, agreements and ledger entries remain part of the guided demo. "
        "This workspace never moves real money."
    )


# --------------------------------------------------------------------------- meetings


def render_meetings_tab(context: EventContext) -> None:
    st.markdown("#### Meetings")
    st.caption(
        "A meeting is proposed, then accepted or declined. No calendar is touched in "
        "simulation mode, and no meeting is marked booked before approval."
    )
    meetings = [
        (contact, contact.meeting)
        for contact in context.contacts.values()
        if contact.meeting is not None
    ]
    if not meetings:
        st.info("No meetings are scheduled or requested yet.")
    for contact, meeting in meetings:
        status = meeting.get("status", "proposed")
        st.markdown(
            f"<div class='card'><div class='thread-head'>"
            f"<div class='thread-avatar'>{escape(''.join(part[0].upper() for part in contact.name.split()[:2]) or '?')}</div>"
            f"<div><div class='thread-name'>{escape(contact.name)}</div>"
            f"<div class='thread-meta'>{escape(contact.kind)} · simulated</div></div>"
            f"<div class='thread-day'>day {meeting.get('day', '?')}</div></div>"
            f"<div class='chips'><span class='chip blue'>{escape(status)}</span></div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    if context.pending is not None and context.pending.kind == "schedule_meeting":
        st.warning(f"Pending meeting approval: {context.pending.summary}")
        st.caption("Open Plans & approvals to approve or request a change.")

    st.markdown("#### Requested slots")
    request_rows = []
    for contact in context.contacts.values():
        state = context.counterparty_states.get(contact.contact_id) or {}
        if state.get("meeting_status") == "requested" or contact.status == "meeting_requested":
            request_rows.append(
                {
                    "contact": contact.name,
                    "status": contact.status,
                    "proposed": ", ".join(state.get("meeting_slots") or []) or "awaiting a slot",
                }
            )
    if request_rows:
        st.table(request_rows)
    else:
        st.caption("No counterparty has requested a slot.")


# --------------------------------------------------------------------------- css


def inject_css() -> None:
    """Small workspace-specific styles; the page also carries the guided-demo CSS."""
    st.markdown(
        """
        <style>
        .ws-nav {display:flex; gap:8px; flex-wrap:wrap; margin:10px 0 14px;}
        .ws-pill {background:#eef3f9; border:1px solid #dde6f1; border-radius:99px;
          padding:3px 10px; font-size:0.72rem; color:#40536c;}
        .ws-metric {background:#ffffff; border:1px solid #e2e9f3; border-radius:12px;
          padding:10px 12px; margin-bottom:8px;}
        .ws-metric b {display:block; font-size:1.05rem; color:#142033;}
        </style>
        """,
        unsafe_allow_html=True,
    )
