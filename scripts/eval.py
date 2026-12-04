"""Run the F11 evaluation: ten scenarios, seven metrics, one Markdown report.

    python -m scripts.eval --offline
    python -m scripts.eval --live --reuse-cache

Offline is the default and needs no key: a keyword client classifies and extracts, so the
numbers are reproducible. Live replaces that client with Groq and measures the real model.
The cache is fresh per invocation unless --reuse-cache is passed, so the warm pass really
is warm and the reported hit rate means something.
"""
import argparse
import sys
import tempfile
from pathlib import Path

from src import llm
from src.eval_client import eval_client
from src.eval_harness import METRIC_ORDER, evaluate, load_scenarios, render_report

sys.stdout.reconfigure(encoding="utf-8")

parser = argparse.ArgumentParser()
parser.add_argument("--offline", action="store_true", help="fake client, no network (default)")
parser.add_argument("--live", action="store_true", help="call Groq for classification and extraction")
parser.add_argument("--scenarios", default="eval/scenarios")
parser.add_argument("--labels", default="eval/labels/vendor_replies.json")
parser.add_argument("--out", default="eval/report.md")
parser.add_argument("--cache", default="logs/eval_cache.json")
parser.add_argument("--reuse-cache", action="store_true", help="keep the cache between invocations")
args = parser.parse_args()

if args.offline and args.live:
    parser.error("choose --offline or --live, not both")
live = args.live

if args.reuse_cache:
    cache_path = Path(args.cache)
else:
    cache_path = Path(tempfile.mkdtemp(prefix="eval-cache-")) / "llm_cache.json"
llm.CACHE_PATH = cache_path

scenarios = load_scenarios(args.scenarios)
client_factory = (lambda: None) if live else eval_client
result = evaluate(
    scenarios,
    labels_path=args.labels,
    client_factory=client_factory,
)

mode = "live" if live else "offline"
print(f"EVALUATION ({mode}) scenarios={len(scenarios)}")
for name in METRIC_ORDER:
    value = result["metrics"][name]
    if name in (
        "closed_within_budget",
        "closed_before_deadline",
        "restart_survival",
        "classifier_macro_f1",
        "cache_hit_rate",
    ):
        shown = f"{value * 100:.0f}%"
    elif name == "wall_clock_per_event":
        shown = f"{value:.3f}s"
    else:
        shown = f"{value:.2f}"
    print(f"  {name:<26} {shown}")

failed = [row for row in result["scenarios"] if not row["expected"]]
print(f"SCENARIO EXPECTATIONS {len(scenarios) - len(failed)}/{len(scenarios)} pass")
for row in failed:
    print(f"  FAIL {row['id']} {row['name']}: {'; '.join(row['problems'])}")

report = render_report(result)
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(report, encoding="utf-8")
print(f"REPORT {out}")

if failed:
    sys.exit(1)
