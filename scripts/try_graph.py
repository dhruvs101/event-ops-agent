"""Manual check against the real Groq API. Needs GROQ_API_KEY in .env.

Runs five sample vendor replies through the graph.
Run from the project root:  python -m scripts.try_graph
"""
import sys

from src.graph import build_graph
from src.state import new_thread

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles can choke on odd encodings

SAMPLES = [
    ("quote", "We can cater pure vegetarian at Rs 260 per head for 80 guests."),
    ("detail_missing", "Tell me more about the menu and the venue before I quote."),
    ("price_moved", "Actually, the price is Rs 300 per head now."),
    ("declined", "Sorry, we are fully booked on that date."),
    ("no_response", "   "),
]

graph = build_graph()

print("Graph diagram (paste into https://mermaid.live to see it):")
print(graph.get_graph().draw_mermaid())
print()

for name, reply in SAMPLES:
    last_quote = 260 if name == "price_moved" else None
    result = graph.invoke(new_thread("cat_01", reply_text=reply, last_quote=last_quote))
    print(f"[{name:14s}] {result['label']:15s} -> {result['action']} ({result['status']})")
    for entry in result["log"]:
        print(f"    {entry}")
    print()
