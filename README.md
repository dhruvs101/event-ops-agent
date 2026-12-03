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
```

## Status

Parts 1-6 and Part 8 are built and tested. Part 8 adds a simulated clock, a cursor-based
mailbox, vendors that play a role, `Send` fan-out, and waiting threads resumed by `tick()`.
Parts 9-11 (negotiator, sponsorship track, evaluation/UI) are pending.
