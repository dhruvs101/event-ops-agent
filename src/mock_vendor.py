"""Stand-in vendors with canned replies. A mock service will replace this in a later part."""
from src.personas import PERSONAS, Persona

VENDORS = {p.vendor_id: p for p in PERSONAS}


def reply_text_for(persona: Persona, kind: str, round_no: int) -> str:
    """kind is "outreach", "followup" or "chase". round_no counts our contacts so far."""
    # Silence first: a vendor stays quiet for its first reply_after_rounds contacts.
    if round_no <= persona.reply_after_rounds:
        return ""
    if persona.temperament == "flaky":
        # Replies once with a promise, then ghosts.
        return "Yes, we can do it! Will send the details shortly." if round_no == 1 else ""
    if persona.temperament == "vague" and kind != "followup":
        return "We will see what we can do, it depends on the menu."
    text = f"Rs {persona.price_per_head} per head for the veg thali."
    if persona.temperament == "pushy_advance":
        text += f" We need {persona.advance_pct}% advance to hold the date."
    return text


def get_reply(vendor_id: str, kind: str, round_no: int) -> str:
    return reply_text_for(VENDORS[vendor_id], kind, round_no)
