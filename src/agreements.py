"""Sponsorship agreements: a plain file per confirmed sponsor. Simulated, nothing is signed."""
from pathlib import Path

from src.purchase_orders import slug


def build_agreement(event: dict, cafe: dict, amount: int, package: str) -> dict:
    return {
        "agreement_number": f"SP-{slug(event['name'])}-{slug(cafe['cafe_id'])}",
        "event": event["name"],
        "event_date": event["date"],
        "cafe_id": cafe["cafe_id"],
        "cafe_name": cafe.get("name", cafe["cafe_id"]),
        "amount_inr": amount,
        "package": package,
        "status": "confirmed",
    }


def render_agreement(agreement: dict) -> str:
    lines = [
        f"# Sponsorship agreement {agreement['agreement_number']}",
        "",
        "SIMULATED: no real agreement, message or payment has been made.",
        "",
        f"Event: {agreement['event']} ({agreement['event_date']})",
        f"Sponsor: {agreement['cafe_name']} ({agreement['cafe_id']})",
        f"Amount: Rs {agreement['amount_inr']}",
        f"Status: {agreement['status']}",
        "",
        "What the sponsor receives:",
        f"- {agreement['package']}",
    ]
    return "\n".join(lines) + "\n"


def write_agreement(agreement: dict, out_dir: str) -> Path:
    folder = Path(out_dir) / "agreements"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{agreement['agreement_number']}.md"
    path.write_text(render_agreement(agreement), encoding="utf-8")
    return path
