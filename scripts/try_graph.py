"""Manual check against the real Groq API. Needs GROQ_API_KEY in .env.
Runs the five catering vendors through the graph.
Run from the project root:  python -m scripts.try_graph
"""
import sys

from src.graph import build_graph
from src.personas import personas_for
from src.state import new_thread

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles can choke on the rupee sign

graph = build_graph()

print("Graph diagram (paste into https://mermaid.live to see it):")
print(graph.get_graph().draw_mermaid())

for persona in personas_for("catering"):
    result = graph.invoke(new_thread(persona.vendor_id))
    print(f"=== {persona.vendor_id} {persona.name} ({persona.temperament}) -> {result['status']}")
    print("\n".join(result["log"]))
    print("quote:", result["quote"])
    print()
