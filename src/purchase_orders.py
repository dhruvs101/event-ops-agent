"""Purchase orders: a plain file per confirmed vendor. Simulated, nothing is really ordered."""
import re
from pathlib import Path


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").upper()


def build_po(event: dict, track: str, quote: dict) -> dict:
    """All the money arithmetic for one order, in whole rupees."""
    people = event["people"]
    total = quote["price_per_head"] * people
    advance_pct = quote["advance_pct"] or 0
    advance = total * advance_pct // 100  # whole rupees, rounded down
    return {
        "po_number": f"PO-{slug(event['name'])}-{slug(track)}-{slug(quote['vendor_id'])}",
        "event": event["name"],
        "event_date": event["date"],
        "track": track,
        "vendor_id": quote["vendor_id"],
        "people": people,
        "price_per_head": quote["price_per_head"],
        "total": total,
        "advance_pct": advance_pct,
        "advance_amount": advance,
        "balance_due": total - advance,
        "approval": "operator exception" if quote["status"] == "approved_exception" else "within rules",
    }


def render_po(po: dict) -> str:
    lines = [
        f"# Purchase order {po['po_number']}",
        "",
        "SIMULATED: no real order, message or payment has been made.",
        "",
        f"Event: {po['event']} ({po['event_date']})",
        f"Track: {po['track']}",
        f"Vendor: {po['vendor_id']}",
        f"Approval: {po['approval']}",
        "",
        f"Headcount: {po['people']}",
        f"Price per head: Rs {po['price_per_head']}",
        f"Total: Rs {po['total']}",
        f"Advance ({po['advance_pct']}%): Rs {po['advance_amount']}",
        f"Balance due: Rs {po['balance_due']}",
    ]
    return "\n".join(lines) + "\n"


def write_po(po: dict, out_dir: str) -> Path:
    folder = Path(out_dir) / "purchase_orders"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{po['po_number']}.md"
    path.write_text(render_po(po), encoding="utf-8")
    return path
