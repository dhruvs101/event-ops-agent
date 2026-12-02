"""Manual check against the real Groq API. Needs GROQ_API_KEY in .env.
Run from the project root:  python -m scripts.try_classifier
"""
import sys

from src.classifier import classify_reply

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles can choke on the rupee sign

SAMPLES = [
    ("Hello! For 80 guests our veg thali is Rs 260 per head.", None),
    ("Sure, what date and how many people?", None),
    ("Sorry, we are fully booked on that date.", None),
    ("Actually our prices went up, it is Rs 300 per head now.", 260),
    ("", None),
]

for text, last_quote in SAMPLES:
    result = classify_reply(text, last_quote=last_quote)
    print(f"{result.label:15} | {text!r}\n{'':15} | {result.reason}")
