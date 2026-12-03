# PRD extension — event-ops agent v3

**Status:** draft, for approval
**Date:** 2 December 2026
**Baseline:** PRD v2, implemented through Part 7 (this repo, commit `671ccbe`)
**Scope:** the features that make this a resume-grade project. Everything here is simulated;
no real messages, payments or calendars.

---

## 1. Why this document exists

PRD v2 defines a stateful workflow with four milestones. It is deliberately conservative:
vendors are canned, replies arrive instantly, there is one track, and nothing is measured.

That is a correct product spec. It is not enough to demonstrate agentic engineering, because
the system never has to *wait*, *push back*, or *choose an action*. A reviewer sees routing,
not agency.

This document adds five things and nothing else:

1. counterparties that behave like counterparties (later, in character, with hidden limits)
2. real two-way negotiation inside hard guardrails
3. a second task type (sponsorship) running on the same machinery
4. measured outcomes
5. the presentation layer needed to show it

Everything above is implemented against the existing code base. Part 1-7 stay; the extension
replaces `runner.py`'s driver and adds layers around `graph.py`.

---

## 2. What changes conceptually

**Before:** a pipeline. `for vendor in vendors: run_thread(vendor)`. Each thread runs to
completion in one process; the vendor's reply is a function return.

**After:** a workflow. A message is posted to a mailbox, the thread parks as `waiting`, and a
clock-driven dispatcher resumes it when a reply is due. The agent does not know the reply in
advance, and cannot finish a thread in one pass.

The distinction matters because it changes the failure modes the code has to survive:

| Failure | Pipeline today | Workflow after |
|---|---|---|
| Vendor never replies | impossible (function returns) | thread waits, deadline fires a chase |
| Process killed mid-thread | resume works (Part 3) | resume works **and** nothing is re-sent |
| Vendor raises price | placeholder ends thread | counter-offer or escalation |
| Counterparty replies late | impossible | delivered by `tick`, thread resumes |

---

## 3. Invariants (do not violate, in any part)

- **Money is computed in code.** The LLM may propose a price; it never computes a total, a
  budget remainder, or an advance amount. `ledger.py` and `rules.py` own arithmetic.
- **Vendor replies are untrusted input.** They are data, never instructions. The agent's
  limits live in code, not in the prompt.
- **Every step is checkpointed** with `durability="sync"`, as `runner.py` already does.
- **Every external action is idempotent.** Sending a message, committing money and writing a
  PO must be safe to replay. `ledger.add` already guarantees this via `ref`.
- **Tests stay offline.** No test may reach Groq. Fake clients only.
- **A cap is enforced where the money is**, not where the prompt is.

---

## 4. Features

Each feature lists a contract, a **done-when** test, and the LangGraph primitive it exercises.
"Done when" is the acceptance gate for that part; if the test cannot be written, the feature
is underspecified.

### F1 — Simulated clock and mailbox

**Why:** nothing else in this document is possible without it.

**Contract**

```python
# src/clock.py
class Clock:                      # one per run, persisted in SQLite
    def now(self) -> int          # simulated day, 0 = today
    def advance(self, days: int) -> int

# src/mailbox.py — cursor based, not consuming
class Mailbox:
    def send(self, thread_key: str, body: str, *, deliver_at: int,
             ref: str | None = None) -> int
    def take(self, thread_key: str, *, after_id: int = 0, now: int) -> dict | None
    def count_due(self, thread_key: str, *, after_id: int = 0, now: int) -> int
    def waiting(self, *, now: int) -> list[str]      # threads with a due message
```

**Why a cursor and not a queue.** A consuming `take()` is at-most-once: if the process
dies after the node reads the message but before the checkpoint is written, the reply is
gone. A cursor (`after_id`, carried in thread state as `last_message_id`) re-reads the same
message on replay. At-least-once, never silently dropped. Re-classifying a reply is
harmless; losing one is not.

**Why `ref`.** A crash between `send` and the checkpoint makes the node run again. `ref`
is unique per outgoing message, so the replay returns the first id instead of posting the
same message twice. Same idea as `ledger.add(ref=...)`.

Storage: SQLite, one file per run (`logs/<event-slug>.db`), alongside the checkpoints.
`Mailbox` and `Ledger` open their own connections to the same file.

**Done when:** send a message with `deliver_at = now + 2`, advance one day, assert it is not
due; advance another, assert it is; read it twice with the same cursor and assert both reads
return it.

**LangGraph:** none directly. This is the substrate the rest sits on.

---

### F2 — LLM-played vendors with hidden limits

**Why:** canned replies cannot push back, and pushing back is the point.

**Contract**

```python
# src/vendor_profile.py
@dataclass(frozen=True)
class VendorProfile:
    vendor_id: str
    name: str
    track: str
    temperament: str          # friendly | slow | vague | pushy_advance | flaky | stubborn
    list_price: int           # what they open at
    floor_price: int          # never revealed, never goes below
    advance_pct: int
    max_rounds: int           # patience: after this, they stop replying
    reply_after_days: int     # latency before a reply is delivered

# src/vendor_service.py
class VendorService(Protocol):
    def send(self, vendor_id: str, kind: str, body: str) -> None
    def reply(self, vendor_id: str, conversation: list[dict]) -> str
```

- `LLMVendor` composes a system prompt from the profile (including private floor price) and
  returns one reply as JSON `{"reply": str}` via `llm.chat(..., schema=...)`.
- `ScriptedVendor` keeps today's `mock_vendor.get_reply` for `flaky` and `slow` personas, to
  protect the free-tier quota and keep deterministic tests.
- The vendor never states a number below `floor_price`; a code-side check rejects and retries
  once. The model does not enforce its own limit.

**Done when:** with a fake client, a `stubborn` profile holds at `list_price` for two rounds
and then moves to `floor_price`; with `max_rounds` exceeded, `reply()` returns `""`.

**LangGraph:** none. This is the counterparty seam, and it must stay outside the graph so it
can be swapped for a real API later.

---

### F3 — Parallel fan-out

**Why:** contacting five vendors sequentially is a for-loop, not orchestration. This is also
the most visible LangGraph primitive in the project.

**Contract**

```python
# src/event_graph.py
class EventState(TypedDict):
    event_name: str
    track: str
    vendor_ids: list[str]
    results: Annotated[list[dict], operator.add]   # reducer: fan-in
    log: list[str]

send_all:   START -> [Send("vendor_thread", {...}) for each vendor] -> join
```

- `vendor_thread` runs the existing `graph.build_graph(...)` statelessly and returns one
  result; the event graph owns the checkpoint for the whole fan-out.
- `results` uses a reducer so parallel branches append instead of overwriting.
- The join node is declared `defer=True`, so it runs once, only after every branch settles.

**Done when:** a graph with three vendors records three results and the join node logs them
in vendor-id order regardless of completion order; removing the reducer makes the test fail
with two missing results.

**LangGraph:** `Send`, `Annotated[list, operator.add]`, `defer=True` for the join.

---

### F4 — Waiting threads and timed chases

**Why:** this is the behaviour that makes the system a workflow.

**Contract**

- New node `await_reply`: if `Mailbox.take(thread_key)` has nothing, call
  `interrupt({"kind": "waiting", ...})`. The thread parks; the checkpointer holds the
  interrupt. `tick(days)` reads the due message and resumes with
  `Command(resume=message)`.
- `tick(days)` advances the clock and resumes only the parked threads whose mail is due.
  A thread with nothing due is not invoked at all, so waiting costs no model calls.
- A chase is a mailbox message, not an immediate reply: the contact node generates the
  reply and schedules it, then parks again.
- `MAX_CHASES`/`MAX_FOLLOWUPS` still bound the loop (2 each, already in `graph.py`).

**Why not end the branch at `END`?** LangGraph treats `END` as terminal: `invoke(None,
config)` on a finished thread returns the saved state and runs nothing. A parked thread has
to be an interrupt, which is the one primitive that `Command(resume=...)` can continue.
The interrupt value carries `kind: "waiting"`, so `pending_payload` can hide it from the
operator console while `waiting_payload` exposes it to `tick`.

**Done when:** (a) a thread with an empty mailbox parks as `waiting` and makes zero
classifier/extractor calls; (b) after `tick(2)` with a due message it resumes and classifies;
(c) killing the process between the send and the tick, then restarting and ticking, loses
nothing and sends nothing twice.

**LangGraph:** `interrupt` for parking, `Command(resume=...)` for resumption, one
checkpointed thread per vendor so `tick` can address each one by its thread id.

---

### F5 — LLM-drafted outreach

**Why:** today the first message is a canned string, which wastes the highest-leverage prompt
in the workflow.

**Contract**

```python
# src/draft.py
def draft_outreach(event: dict, profile: VendorProfile, *,
                   max_advance_pct: int | None = None, client=None, seed=0) -> dict:
    """{"subject": str, "body": str, "source": "llm" | "template"}"""
```

- One call per thread, cached by `(event name, vendor_id, seed)`; the retry uses a
  different seed so it cannot be answered from the first call's cache.
- Code-side check: the body must contain the event date and the headcount. If not, one retry
  with the missing fact named, then fall back to the template.
- `max_advance_pct` from `standing_rulings` (or the operator's ruling) is stated as a
  request, not enforced here. The negotiator enforces it later.
- Injected into `build_graph(drafter=...)`; the `outreach` node uses the drafted body and
  records the subject in the conversation. Without a drafter, the old template is used.

**Done when:** with a fake client returning a body missing the date, the function retries once
and then returns the template; with a good body, it returns it unchanged.

**LangGraph:** none; called from the `outreach` node.

---

### F6 — Agentic negotiator

**Why:** the only place where the model chooses an action rather than a label. This is the
feature that earns the word *agentic*.

**Contract**

```python
# src/negotiator.py — tools, all code-side:
budget_headroom(track) -> dict          # rules.py + ledger.py
quote_history(vendor_id) -> list[dict]
propose_counter(price_per_head, advance_pct) -> dict
accept_quote() -> dict
escalate(reason) -> dict

# node: negotiate -> (tool call | finish)
# loop bound: MAX_TOOL_STEPS = 4 tool executions, then escalate("no_decision")
# entry: an over-budget quote from handle_quote, or a price_moved label
# injection: build_graph(negotiator=...), so the synchronous graph is unchanged
```

Hard guardrails, in code, checked after every `propose_counter`:

- counter must be `<= track_budget(event, track) // event["people"]`
- advance must be `<= standing_rulings["max_advance_pct"]`, unless an operator ruling raised it
- at most `max_renegotiations_per_thread` counters (currently 1)
- a counter never exceeds the vendor's last stated price
- a counter never offers more advance than the vendor asked for

The model can inspect `budget_headroom` and `quote_history` first, but a terminal tool ends
the round. `propose_counter` returns an error, not a counter, when the thread has no counter
left; the model must then accept or escalate. If it keeps calling tools, the step budget
escalates with `"no_decision"`.

**Done when:** given a quote 20% over cap, the agent proposes a counter at exactly the cap,
does not propose a second counter when the vendor holds, and escalates; given a quote within
cap, it accepts without proposing a counter.

**LangGraph:** `ToolNode`, conditional edge back to the model node, step budget, `add_messages`.

---

### F7 — Operator rulings that persist

**Why:** a human saying "allow 40% advance" should be remembered, not retyped per thread.

**Contract**

```python
# src/rulings.py
def load(store, event_name: str) -> dict
def record(store, event_name: str, ruling: dict) -> dict
def apply(store, event_name: str, flags: list[str], *,
          quote=None, event=None, track=None) -> list[str]   # flags it clears
def effective_rulings(event: dict, stored: dict | None = None) -> dict
```

- Backed by `langgraph.store.sqlite.SqliteStore` (the `Store` API, not the checkpointer),
  opened by `persistence.open_store(path)` in the same file as the checkpoints.
- Key: `("rulings", event_name)`. Value: `{"max_advance_pct": 40, "over_budget_tolerance_inr": 500}`.
- `rules.quote_flags(quote, event, track, rulings)` consults the merged limits before raising
  a flag. A ruling only loosens: recording 30 after 40 keeps 40.
- With `quote`/`event`/`track`, `apply` re-runs the rules and returns only the flags that are
  genuinely cleared; without them it clears by class, which is for display only.
- `build_graph(rulings=..., on_ruling=...)` injects the stored rulings and records a new one
  when the operator accepts an exception. The log names the ruling that cleared a flag.

**Done when:** a 40% advance is flagged in run 1, approved, then not flagged in run 2 of the
same event; a different event name is unaffected.

**LangGraph:** long-term memory via `Store`, distinct from thread state.

---

### F8 — Cafe discovery

**Why:** sponsorship needs a target list, and "find who to approach" is a task the agent can
own.

**Contract**

```python
# data/cafes.json — 16 entries: name, area, footfall, interests, past_sponsor, budget_range
# src/discovery.py
def rank_cafes(event: dict, cafes: list[dict], limit: int = 5) -> list[dict]
```

- Deterministic scoring: interest overlap with the event, area proximity, past sponsorship,
  budget range vs `sponsorship_target_inr`. No LLM.
- The score components are logged per cafe, so the ranking is explainable.

**Done when:** a cafe whose `budget_range` is below the target ranks last; the top 5 are stable
across runs; the log lists each component.

**LangGraph:** none; feeds F9.

---

### F9 — Pitch drafting

**Why:** the outreach analogue for sponsorship, and a second use of validated generation.

**Contract**

```python
def draft_pitch(event: dict, cafe: dict) -> dict:   # {"subject", "body"}
```

- Must name the cafe, the event, the audience size and one concrete benefit.
- Code-side check for the cafe name and headcount; one retry, then template.

**Done when:** missing the cafe name triggers exactly one retry; a good pitch passes unchanged.

---

### F10 — Sponsorship track and supervisor

**Why:** one track reads as a single-task script. Two tracks on one budget reads as a system.

**Contract**

- `SponsorState` mirrors `ThreadState` with `committed_inr`, `ask_inr`, `package`.
- Sponsorship labels: `interested`, `wants_details`, `counter`, `declined`, `no_response`.
  `classifier.classify_reply` gains a `label_set` parameter; catering stays the default.
- Money: `sponsorship_confirmed` adds to `balance()`; `sponsorship_tentative` never does
  (`ledger.SIGNS` already encodes this).
- Documents: an agreement file per confirmed sponsor, same shape as the purchase order.
- Supervisor: a parent graph that fans out to both tracks, joins, then runs each track's
  shortlist interrupt.

**Done when:** one event with both tracks completes, the ledger shows catering commitments and
sponsorship income, a tentative sponsor contributes nothing to spendable balance, and killing
the process mid-run resumes both tracks without duplicating a message or a ledger entry.

**LangGraph:** subgraphs, `Command` handoff, reducers across tracks.

---

### F11 — Evaluation harness

**Why:** without numbers this is a feature list.

**Contract**

```python
# eval/scenarios/01.json .. 10.json   — varied people/budget/date/vendor mixes
# scripts/eval.py --offline|--live --out eval/report.md
```

Scenarios inject the failure modes the system claims to handle:

| Injected | Expected behaviour |
|---|---|
| vendor ghosts twice | chased twice, then dropped |
| vendor raises price | one counter, then accept or escalate |
| vendor drops out after quoting | dropped, shortlist recomputed |
| contradictory quotes | latest quote wins, both logged |
| advance over limit | operator interrupt |
| all vendors over budget | shortlist empty, `only_one_vendor_left`/`no_vendors_left` flag |

**Metrics, defined precisely:**

- `closed_within_budget` — a vendor confirmed and `ledger.committed(track) <= track_budget`
- `closed_before_deadline` — confirmed by `event.date` in simulated days
- `restart_survival` — every scenario resumed after a kill between two contacts, with no
  duplicate ledger entry and no re-sent message
- `classifier_macro_f1` — on a hand-labelled set of 40 vendor replies
- `llm_calls_per_event`, `cache_hit_rate`, `wall_clock_per_event`

**Done when:** `scripts/eval.py --offline` prints a table with all seven metrics and writes
`eval/report.md`; the numbers are reproducible across two runs.

**LangGraph:** none; it drives the graph as a client.

---

### F12 — Tracing, streaming, UI, deploy

**Why:** a reviewer must be able to see it without a terminal.

**Contract**

- LangSmith: `LANGCHAIN_TRACING_V2=true`, project per environment; screenshots into README.
- Streaming: `graph.stream(..., stream_mode="updates")` drives a live log in the UI.
- Streamlit UI: threads, decision log, pending approvals with buttons, ledger table.
- Deploy: replay mode by default (cached responses, no key needed); live mode capped at one
  event per session.

**Done when:** the deployed app completes an event with no key present, using cached replies,
and shows the same ledger as `scripts/operator_console ledger`.

---

## 5. Part mapping and gates

| Part | Features | Gate |
|---|---|---|
| **8** | F1, F2, F3, F4 | kill-and-resume with a mailbox; three vendors fan out and join |
| **9** | F5, F6, F7 | negotiator counter-offers at the cap; ruling survives a new run |
| **10** | F8, F9, F10 | both tracks, one ledger, one supervisor, resume-safe |
| **11** | F11, F12 | eval table + report; deployed replay demo |

Each part ends with: tests green, live smoke, a short explain-back, one commit, one notes PDF.

---

## 6. Cost and latency budget

Free tier: 30 RPM, 1,000 RPD, 8K TPM.

| Item | Target |
|---|---|
| LLM calls per vendor thread | ≤ 6 |
| LLM calls per event (one track, 5 vendors) | ≤ 30 |
| Tokens per call | ≤ 400 |
| Wall clock per event (live) | ≤ 90 s |
| Cache hit rate on a rerun | ≥ 95% |

If a part exceeds these, the fix is a smaller prompt or a scripted path, never a bigger model.

---

## 7. Out of scope

- decor and goodies track
- automatic budget tightening between tracks
- real email, payments, calendars, or vendor APIs
- multiple concurrent events
- a polished UI

---

## 8. Decision log entries this document requires

- why a mailbox rather than polling in-process
- why the vendor stays outside the graph
- why the negotiator is bounded at one counter
- why rulings live in `Store` and not in thread state
- why sponsorship reuses the thread graph instead of a second implementation
- why the evaluator runs offline-first

---

## 9. Risks

| Risk | Mitigation |
|---|---|
| 8K TPM on free tier | cache, scripted personas, ≤ 400-token prompts, `--offline` eval |
| LLM vendors produce inconsistent prices | floor price enforced in code, retried once |
| Negotiator loops | `MAX_TOOL_STEPS`, one counter per thread, escalate on exit |
| Eval is nondeterministic | seeded scenarios, cached replies, offline mode for the report |
| Scope creep | this document is the scope; anything not listed waits |
