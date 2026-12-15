# Event-ops agent

A simulated event manager built with LangGraph. It runs catering and sponsorship
conversations with simulated vendors, pauses once for an operator decision, and keeps every
rupee in a plain-arithmetic ledger. Everything is simulated; nothing is sent or paid.

## Run

```powershell
# offline tests: no API key, no network
.venv\Scripts\python.exe -m pytest -q

# the synchronous vendor threads, then the shortlist (offline)
.venv\Scripts\python.exe -m scripts.operator_console run --offline

# the waiting workflow: send, park, tick the clock, resume
.venv\Scripts\python.exe -m scripts.waiting_demo --offline --fresh

# drafting, negotiation and a ruling that survives a new run
.venv\Scripts\python.exe -m scripts.negotiation_demo --offline --fresh

# ten failure-mode scenarios, seven metrics, a Markdown report
.venv\Scripts\python.exe -m scripts.eval --offline

# replay-mode UI: no key needed
.venv\Scripts\python.exe -m streamlit run ui/app.py

# seeded replay: 27 instructions, 190 recorded events, Rs 50,000 confirmed
.venv\Scripts\python.exe -m scripts.replay_demo --verify
```

## Status

Parts 1-6 and 8-11 are built and tested. Part 8 adds a simulated clock, a cursor-based
mailbox, vendors that play a role, `Send` fan-out, and waiting threads resumed by `tick()`.
Part 9 adds a drafted first message, a bounded tool-calling negotiator, and operator rulings
stored in the `Store` so a later run does not re-flag what a human already allowed.
Part 10 adds explainable cafe discovery, a validated sponsorship pitch, a second thread where
money is income (confirmed vs tentative), and a supervisor that runs both tracks for one
operator approval. Part 11 adds the evaluation harness, streaming updates and the Streamlit
view. Part 12 turns the public page into a day-by-day guided simulation with a visible
mailbox, waiting room, multi-turn replies and a staged approval. Part 13 adds the V2
sponsorship foundation: one event-level target, independent stall slots, offer states and
deterministic allocation. Part 14 adds plan versions and the rejection-to-revision loop.
Part 15 adds the persistent Operator Agent: rule-based intent parsing (with optional Groq
interpretation), a serialisable event context, an activity feed, and approval-gated
allocation and meeting proposals. Part 16 adds realistic simulated counterparties: private
profiles and limits, multi-turn memory, delayed and incomplete replies, counteroffers,
withdrawals and meeting requests, with deterministic fixtures as the offline default.
Part 17 adds the V2 agent workspace: a persistent operator chat beside contacts, live
activity, plan review, finance and meetings, with streamed tool and state events. The
agent workspace is now the default page, with the guided demo one switch away. Part 18 adds
the reliability layer: checkpoint and
idempotency tests, a redacted execution log with a safe retry, and a seeded Campus Fest
replay that always produces the same money and events.

## Sponsorship objectives (V2 foundation)

`src/objective.py` keeps three things separate: the event-level revenue target, the
number of stall slots, and each sponsor's offer. A Rs 50,000 target across three stalls is
one objective and three slots; it is not Rs 50,000 per sponsor and it is not divided
silently. Offers move through `interested`, `negotiating`, `tentative`, `approved` and
`confirmed`, and only confirmed offers count toward the target. The summary always reports
potential, tentative, approved and confirmed money, the confirmed shortfall, and how many
slots are filled, so a full stall board with a revenue gap stays visible.

The model is deterministic and offline. Optional event fields:

| Field | Default | Meaning |
|---|---|---|
| `sponsorship_required_stalls` | `1` | Number of independent stall slots |
| `sponsorship_allocation_mode` | `flexible` | `equal` only when the user explicitly asks |
| `sponsorship_per_stall_inr` | none | Required for `equal`; must multiply exactly to the target |
| `sponsorship_slot_minimums` | `{}` | Per-slot floors, e.g. `{"slot_1": 20000}` |

Money stays as whole rupees, the same unit the ledger already uses.

## Rejection and revision

`src/revisions.py` treats a rejection as a change request, not the end of the workflow.
The human's reason is stored with the plan version, only the affected track is rebuilt, and
the other track and its objective summary are preserved. A revised plan goes back to
`awaiting_approval`; approving it invalidates the superseded version's approval, and the
change log keeps every version, reason and change summary. `commit()` returns its
side-effect references once, so replaying it cannot duplicate a booking or confirmation.

## Operator Agent

`src/operator.py` is the V2 conversational layer. A LangGraph loop in
`src/operator_graph.py` plans one instruction into an ordered list of allowed tools, executes
them one at a time, observes each result, and only then finishes. That is what lets one
sentence set the objective, source cafes and caterers, and start outreach:

```python
agent.handle("two day campus event want dinner and 50k in sponsorships through 3 stalls")
agent.handle("Find cafes for sponsorship and also contact caterers for dinner.")
agent.handle("Message these cafes.")
```

Collective references (`these cafes`, `the caterers`, `all of them`) resolve against the
discovered contacts and never become a fake contact id. Cafes and caterers have separate
outreach tools, and unknown named contacts get a clarifying question instead of a failed tool
call. The same context survives follow-up instructions:

```python
from src.cafes import load_cafes
from src.operator import EventContext, OperatorAgent

agent = OperatorAgent(EventContext.from_event(event), cafes=load_cafes())
agent.handle("I need Rs 50,000 in sponsorships through three stalls. Find cafes.")
agent.handle("Find six candidates.")
agent.handle("Show status.")
```

Offline, planning is deterministic, so a replay is identical. The rules cover compound
instructions, collective references and constraint wording such as "don't accept less than".
Passing a Groq client only helps with sentences the rules cannot classify: the model returns a
JSON intent list, the code validates every name and value, and the rules take over if the
answer is invalid. Money, slot capacity, allocation and approval remain deterministic.

Approval is enforced in the model, not just the page. `allocate_sponsor` reserves a slot and
creates a pending approval; only a human `approve` calls `confirm`. A rejection releases the
slot and leaves confirmed money unchanged. `schedule_meeting` proposes a simulated time and
never books it before approval. Outreach is a stored draft labelled simulated; no message,
booking or payment leaves the machine.

`EventContext.to_dict()` / `from_dict()` and `save()` / `load()` round-trip the objective,
offers, allocations, contacts, conversation, activity and any plan review. A restarted
session can therefore resume with `agent.handle("Approve.")`.

## Simulated counterparties

`src/counterparty.py` replaces the old one-line reply scripts with a profile/state/reply
seam. A `CounterpartyProfile` holds the public terms a counterparty will discuss and the
private limits it never reveals (`floor_inr`, `ceiling_inr`, `max_advance_pct`). The
organiser's budget is not a field, so it cannot leak through a prompt or a reply. For a cafe
these are total rupees; for a caterer they are rupees per head.

Five behaviours are covered by fixtures:

| Persona | Behaviour |
|---|---|
| `cautious_cafe` | asks about footfall, visibility, electricity and furniture before money |
| `experienced_caterer` | opens high, concedes slowly, never quotes below its floor |
| `unreliable_vendor` | delays replies, leaves fields missing, may withdraw or go quiet |
| `budget_vendor` | lower price with a limited menu and capacity trade-offs |
| `noncommittal_sponsor` | interested, but the offer stays tentative pending internal approval |

`ScriptedCounterparty` is deterministic and needs no key. The same profile, state and
conversation always produce the same reply, including a seeded withdrawal for the
unreliable persona. A profile can set `decline_round` to reject at a chosen turn, and
`max_rounds` ends the thread with silence. `LLMCounterparty` plays the rich personas with one
structured model call when a client is passed, then clamps every amount in code and falls
back to the scripted reply if the model returns invalid JSON or an unknown action.
`RoutedCounterparty` keeps the uncertain personas on the deterministic script and sends the
rest to the model.

The operator can drive the loop:

```python
agent.handle("Contact Campus Brew.")
agent.handle("Check replies.")
agent.handle("Tell Campus Brew electricity and furniture are included.")
agent.handle("Check replies.")          # the cafe counteroffers inside its private range
agent.handle("Allocate the top offer.")  # still tentative, still awaiting approval
agent.handle("Approve.")                 # only now is revenue confirmed
```

`CounterpartyState` remembers the phase, the current offer, the meeting status and the next
reply day. A delayed reply is due on a later simulated day; `agent.handle("Next day.")`
advances the clock. A counteroffer is recorded as a `tentative` offer, never as confirmed
revenue, and a meeting request creates a pending approval instead of a calendar booking.
State is serialised with the event context, so a reload resumes the same conversation.

## Evaluation

`scripts/eval.py` drives the workflow as a client and writes `eval/report.md`. It runs ten
scenarios twice: a control run and a run killed between two contacts. Offline, the classifier
and extractor are keyword rules, so the numbers reproduce exactly.

| Metric | What it measures |
|---|---|
| `closed_within_budget` | a vendor was confirmed and the commitment fits the track budget |
| `closed_before_deadline` | confirmation happened by the event date on the simulated calendar |
| `restart_survival` | the restarted run has identical messages, ledger refs and state |
| `classifier_macro_f1` | mean F1 over five labels on 40 hand-labelled vendor replies |
| `llm_calls_per_event` | cold model calls per scenario |
| `cache_hit_rate` | warm-pass hits divided by hits plus cold calls |
| `wall_clock_per_event` | mean warm-pass wall clock per scenario |

## UI and tracing

`ui/app.py` is the public Streamlit page. The default **Agent workspace** opens on a
chat-style brief: describe the event, then keep talking while contacts, activity, plans,
finance and meetings update around the conversation. The **Guided demo** in the sidebar
runs a day-by-day simulation instead:

- Discovery scores the local cafe directory and explains every component of the score.
- The agent writes a personalised first message to three caterers and the top two cafes.
  Day 0 is only outreach: every thread is parked in the mailbox.
- The **Simulation clock** offers **Advance one day**, **Skip to decision**, **Approve plan**
  and **Reject plan**. Each day reveals only the replies that are due; the waiting room shows
  which threads are parked and which day each reply is expected.
- Due replies wake only their own thread. A vendor that asks for details gets a follow-up;
  a cafe that asks for the package gets the audience details.
- Conversations are multi-turn chat threads, with classifier and rule notes underneath.
- When every thread is settled, the run pauses once for approval. Approving books the
  cheapest caterer, confirms held sponsorship, writes the PO and agreements, and updates
  the ledger. Rejecting books nothing.

Replay mode is the default. The sidebar has a **Live mode (Groq)** toggle for classification
and extraction; it is disabled until `GROQ_API_KEY` is set. `UI_LIVE=1` makes Live the
default for a new session. Vendor and cafe messages stay scripted in both modes.

LangSmith tracing needs no code change: set `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_API_KEY`
and `LANGCHAIN_PROJECT` in `.env` (see `.env.example`) before a live run.

## Agent workspace and streamed events

**Agent workspace** is the default and the sidebar can switch to **Guided demo**. The
workspace keeps one persistent `OperatorAgent` in the session, so follow-up instructions
build on the same event state instead of restarting the run.

- **Agent** is the primary surface: contacts on the left, the operator chat in the centre,
  and the objective, live activity and stall board on the right. A pending approval appears
  inline in the conversation, alongside quick actions and a short **Run the Campus Fest
  walkthrough** button.
- **Contacts** keeps one thread per cafe or vendor, with inbound and outbound simulated
  messages, offer state, next action and a private simulator note.
- **Activity** is the observable execution feed: tools requested and completed, messages,
  waiting states, constraint changes, approvals, plan revisions and ledger changes. Each row
  is also expandable to the safe input and result summary. Private chain-of-thought is never
  shown.
- **Plans & approvals** shows the pending approval with its payload, approve and
  request-changes controls, editable target and stall count, and the plan version history.
- **Finance** separates target, potential, tentative, approved and confirmed money, then
  shows the shortfall, stall occupancy, offers and allocations. Only confirmed money reduces
  the shortfall.
- **Meetings** shows proposed, confirmed and declined simulated meetings and any requested
  slots. No calendar is touched.

`OperatorAgent.handle(..., on_event=callback)` emits small, JSON-safe dictionaries as the
work runs: `task_started`, `plan_created`, `decision_selected`, `node_started`,
`tool_requested`, `tool_completed`, `plan_observed`, `message_sent`, `message_received`,
`counterparty_waiting`, `constraint_updated`, `approval_requested`, `plan_revised`,
`ledger_updated`, `meeting_proposed`, `meeting_confirmed`, `plan_completed` and
`task_completed`. The Streamlit workspace writes them into a live
status container instead of waiting for the final reply. The persisted `activity` and
`tool_calls` lists remain the durable feed after a rerun.

Replay remains the default. The **Live mode (Groq)** toggle only changes interpretation; the
workspace still uses the deterministic `ScriptedCounterparty` unless a simulator is passed in
code.

## Replay, observability and demo safety

`src/replay.py` defines a seeded Campus Fest scenario: one event, three cautious cafes and
27 fixed instructions. Offline it always ends with three filled stalls, Rs 50,000 confirmed,
no shortfall and the same 190 execution events. `run_scenario()` returns the event context,
the replies and a recorded event list; `compare_runs()` proves two runs are identical.

```python
from src.replay import CAMPUS_FEST, compare_runs, run_scenario

first = run_scenario(CAMPUS_FEST)
second = run_scenario(CAMPUS_FEST)
assert first.matches_expected()
assert all(compare_runs(first, second).values())
first.save("output/replay-campus-fest.json")
```

The workspace intake also has **Open the Campus Fest replay**, which loads that finished run
as a live, inspectable session. The replay artefact contains the simulated context and the
UI-safe events, never a key or a private counterparty limit.

`src/observability.py` adds an append-only `RunLog`. It redacts `GROQ_API_KEY`-style values,
bearer tokens and secret-looking keys, counts failures and retries, and produces a safe
recovery suggestion. The operator accepts `event_log=` and records every streamed event in
it; the Activity tab exposes the summary. A failed step can be retried with **Retry the last
failed step** or `agent.handle("Retry the last step.")`. A retry repeats only a local,
simulated tool: allocation and meetings still stop at human approval.

`tests/test_part18.py` covers the specification's restart and idempotency cases: a pending
allocation survives `save()`/`load()` and confirms once, approving twice does not duplicate
money, a meeting request survives a restart and books once, changing the target keeps the
conversation, and a partially filled stall board still reports the revenue shortfall.

For a hosted demo, the public page needs no visitor key and each browser session starts with
its own event. **Start over** and **New event** clear that session; the seeded replay is the
fastest way to return to a known, fully populated state. Nothing is shared or written back to
the repository.

## Deploy on Streamlit Community Cloud

The app is public and replay mode needs no key, so deployment is a repository selection and
one click:

1. Sign in at <https://share.streamlit.io> with GitHub.
2. Choose **Create app** and select `dhruvs101/event-ops-agent`, branch `main`.
3. Set **Main file path** to `ui/app.py`.
4. Open **Advanced settings** and choose **Python 3.12** (Community Cloud ignores
   `runtime.txt`; the version comes from this dialog).
5. Click **Deploy**.

No secrets are required for the default replay mode. To enable the **Live mode** toggle,
add the key under **Settings → Secrets** and reboot the app:

```toml
GROQ_API_KEY = "your_key"
# optional: start new sessions in Live mode
UI_LIVE = "1"
```

Live mode uses Groq only for classification and extraction. It never sends a real vendor
message, charges a real card or signs a real agreement.

The page keeps one event per browser session and never sends a real message or payment, so a
public URL is safe to share.

