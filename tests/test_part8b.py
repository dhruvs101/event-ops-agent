"""Part 8, feature 2: vendors with a private floor and finite patience."""
import json

import pytest

from src.personas import PERSONAS
from src.vendor_profile import PROFILES, VendorProfile
from src.vendor_service import (
    LLMVendor,
    RoutedVendor,
    ScriptedVendor,
    clamp_to_floor,
    prices_in,
)


def stubborn() -> VendorProfile:
    return VendorProfile(
        vendor_id="cat_x",
        name="Test Caterer",
        track="catering",
        temperament="stubborn",
        list_price=300,
        floor_price=240,
        advance_pct=20,
        max_rounds=4,
        reply_after_days=1,
    )


def conversation(*vendor_replies):
    """One agent turn per reply, with the vendor's answer after it (None = no answer)."""
    messages = []
    for round_no, body in enumerate(vendor_replies, 1):
        messages.append(
            {"role": "agent", "kind": "outreach", "round": round_no, "body": "Can you quote?"}
        )
        if body is not None:
            messages.append({"role": "vendor", "body": body})
    return messages


def quoted(price: int) -> str:
    return json.dumps({"reply": f"Rs {price} per head for the veg thali."})


# ---- the profile ----

def test_every_persona_has_a_profile_with_a_floor_below_the_opening_price():
    assert set(PROFILES) == {persona.vendor_id for persona in PERSONAS}
    for persona in PERSONAS:
        profile = PROFILES[persona.vendor_id]
        assert profile.floor_price < profile.list_price
        assert profile.reply_after_days == persona.reply_after_rounds


def test_a_floor_above_the_opening_price_is_refused():
    with pytest.raises(ValueError, match="floor_price"):
        VendorProfile("x", "X", "catering", "stubborn", 300, 320, 20, 4, 1)


def test_an_unknown_temperament_is_refused():
    with pytest.raises(ValueError, match="temperament"):
        VendorProfile("x", "X", "catering", "chaotic", 300, 240, 20, 4, 1)


# ---- the model-played vendor ----

def test_a_stubborn_vendor_holds_then_moves_to_the_floor(make_client):
    client = make_client(quoted(300), quoted(300), quoted(240))
    vendor = LLMVendor(profiles={"cat_x": stubborn()}, client=client)

    first = vendor.reply("cat_x", conversation(None))
    second = vendor.reply("cat_x", conversation("Rs 300 per head.", None))
    third = vendor.reply("cat_x", conversation("Rs 300 per head.", "Rs 300 per head.", None))

    assert "Rs 300" in first and "Rs 300" in second
    assert "Rs 240" in third
    assert len(client.calls) == 3


def test_a_reply_below_the_floor_is_retried_then_clamped(make_client):
    client = make_client(quoted(200), quoted(200))
    vendor = LLMVendor(profiles={"cat_x": stubborn()}, client=client)

    reply = vendor.reply("cat_x", conversation(None))

    assert "Rs 240" in reply
    assert "Rs 200" not in reply
    assert len(client.calls) == 2
    assert "below" in client.calls[1]["messages"][1]["content"]


def test_patience_runs_out_and_the_vendor_goes_silent(make_client):
    client = make_client(quoted(300))
    vendor = LLMVendor(profiles={"cat_x": stubborn()}, client=client)

    # max_rounds is 4; a fifth agent turn means the vendor has stopped answering.
    assert vendor.reply("cat_x", conversation(*[None] * 5)) == ""
    assert client.calls == []


def test_the_floor_is_enforced_in_code_not_only_in_the_prompt():
    assert prices_in("Rs 200 or Rs 1,250 per head") == [200, 1250]
    assert clamp_to_floor("We can do Rs 200 per head.", 240) == "We can do Rs 240 per head."
    assert clamp_to_floor("Rs 240 is our best.", 240) == "Rs 240 is our best."


def test_an_unknown_vendor_is_refused_before_any_model_call(make_client):
    vendor = LLMVendor(profiles={"cat_x": stubborn()}, client=make_client(quoted(300)))
    with pytest.raises(KeyError):
        vendor.send("nobody", "outreach", "hello")


# ---- the scripted vendors ----

def test_scripted_vendor_uses_the_round_from_the_conversation():
    scripted = ScriptedVendor()
    assert "Rs 260" in scripted.reply("cat_01", conversation(None))
    assert scripted.reply("cat_05", conversation(None)) != ""
    assert scripted.reply("cat_05", conversation("Yes, will send details.", None)) == ""


def test_flaky_and_slow_are_routed_away_from_the_model(make_client):
    client = make_client(quoted(999))
    service = RoutedVendor(client=client)

    reply = service.reply("cat_05", conversation(None))  # flaky: scripted

    assert reply != ""
    assert client.calls == []  # no model call for a scripted persona


def test_a_model_vendor_is_routed_to_the_model(make_client):
    client = make_client(quoted(260))
    service = RoutedVendor(client=client)

    reply = service.reply("cat_01", conversation(None))

    assert "Rs 260" in reply
    assert len(client.calls) == 1
