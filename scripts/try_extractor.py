"""Manual check against the real Groq API. Needs GROQ_API_KEY in .env.
Run from the project root:  python -m scripts.try_extractor
"""
import sys

from src.extractor import ExtractionError, extract_quote

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles can choke on the rupee sign

SAMPLES = [
    "Hello! For 80 guests our veg thali is Rs 260 per head.",
    "Rs 250 per head, but we need 60% advance to hold the date.",
    "It will be Rs 1,200 per head for the premium menu, 30% advance.",
    "Two hundred sixty rupees per head.",  # number in words: grounding should reject it
]

for text in SAMPLES:
    try:
        print(extract_quote(text), "<-", text)
    except ExtractionError as error:
        print("FAILED:", error, "<-", text)
