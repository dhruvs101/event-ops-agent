"""Book the cheapest caterer after the operator approves the event plan.

The supervisor confirms held sponsorship offers on approval. Catering is booked here, in
one small function, so the Streamlit page stays a thin shell and the rule is testable
without a browser. The shortlist is already cheapest-first (see `src.rules.rank_quotes`).
"""
from src.confirm import confirm_vendor


def cheapest_quote(shortlist: list[dict]) -> dict | None:
    """The first quote on a sorted shortlist, or None when there is nothing to book."""
    return shortlist[0] if shortlist else None


def book_catering(event: dict, shortlist: list[dict], ledger, out_dir: str) -> dict | None:
    """Commit the cheapest clean quote and write its purchase order.

    Returns {"vendor_id", "path", "po"} or None when no vendor quoted. Safe to call twice:
    the ledger treats a repeated commitment as a no-op and the PO file is overwritten.
    """
    quote = cheapest_quote(shortlist)
    if quote is None:
        return None
    path, po = confirm_vendor(event, "catering", quote, ledger, out_dir)
    return {"vendor_id": quote["vendor_id"], "path": str(path), "po": po}
