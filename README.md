# Event-ops agent

A simulated event manager built with LangGraph. It runs catering, decor/goodies and
sponsorship conversations with simulated vendors and pauses for operator decisions.
Work in progress.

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
```

## Status

Parts 1-6 and 8-10 are built and tested. Part 8 adds a simulated clock, a cursor-based
mailbox, vendors that play a role, `Send` fan-out, and waiting threads resumed by `tick()`.
Part 9 adds a drafted first message, a bounded tool-calling negotiator, and operator rulings
stored in the `Store` so a later run does not re-flag what a human already allowed.
Part 10 adds explainable cafe discovery, a validated sponsorship pitch, a second thread where
money is income (confirmed vs tentative), and a supervisor that runs both tracks for one
operator approval. Part 11 (evaluation harness and UI) is pending.
