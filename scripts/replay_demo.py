"""Run and verify a seeded replay scenario offline.

    python -m scripts.replay_demo
    python -m scripts.replay_demo --verify
    python -m scripts.replay_demo --out output/replay-campus-fest.json

No API key, network or Streamlit session is needed. The same command always produces
the same events, messages and money.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:  # allow `python scripts/replay_demo.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import replay


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="campus-fest", help="scenario key")
    parser.add_argument(
        "--out",
        default="output/replay-campus-fest.json",
        help="where to write the replay artefact",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="run twice and fail if the events, messages or money differ",
    )
    args = parser.parse_args(argv)

    scenario = replay.get_scenario(args.scenario)
    run = replay.run_scenario(scenario)
    print(f"Scenario: {scenario.title}")
    print(f"Events: {len(run.events)}")
    print(f"Summary: {run.summary}")
    if not run.matches_expected():
        print(f"Mismatch: {run.mismatch()}")
        return 2

    if args.verify:
        second = replay.run_scenario(scenario)
        comparison = replay.compare_runs(run, second)
        print(f"Replay comparison: {comparison}")
        if not all(comparison.values()):
            return 3

    target = run.save(args.out)
    print(f"Wrote {target}")
    print("All money, messages and meetings are simulated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
