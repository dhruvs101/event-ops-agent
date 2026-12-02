"""Confirm a vendor: commit the money in the ledger first, then write the purchase order."""
from src.ledger import Ledger, LedgerError
from src.purchase_orders import build_po, write_po


def confirm_vendor(event: dict, track: str, quote: dict, ledger: Ledger, out_dir: str):
    """Returns (path of the purchase order, the order). Safe to run again after a crash."""
    po = build_po(event, track, quote)
    others = [v for v in ledger.committed_vendors(track) if v != quote["vendor_id"]]
    if others:
        raise LedgerError(f"{track} already has a confirmed vendor: {others[0]}")
    # An operator-approved exception may go over the track budget, but never over the real money.
    ledger.commit(
        event, track, quote["vendor_id"], po["total"],
        over_track_ok=quote["status"] == "approved_exception",
    )
    return write_po(po, out_dir), po
