"""F12: turn graph state and the ledger into rows a page can render.

No Streamlit import lives here. The UI is a thin shell over these functions, and the tests
exercise the same rows the page shows, without starting a browser.
"""
from src.runner import pending_payload, thread_config, waiting_payload


def rupees(amount) -> str:
    if amount is None:
        return "-"
    return f"Rs {amount:,}"


def vendor_rows(graph, event_name: str, vendor_ids: list[str]) -> list[dict]:
    rows = []
    for vendor_id in vendor_ids:
        config = thread_config(event_name, vendor_id)
        values = graph.get_state(config).values
        pending = pending_payload(graph, config)
        waiting = waiting_payload(graph, config)
        quote = (values or {}).get("quote") or {}
        rows.append(
            {
                "vendor_id": vendor_id,
                "status": (values or {}).get("status", "not started"),
                "price_per_head": quote.get("price_per_head"),
                "advance_pct": quote.get("advance_pct"),
                "flags": ", ".join((values or {}).get("flags", [])) or "-",
                "pending": pending["kind"] if pending else "",
                "waiting": bool(waiting),
            }
        )
    return rows


def catering_rows(results: list[dict]) -> list[dict]:
    vendors = [result for result in results if result.get("track") == "catering"]
    vendors.sort(key=lambda result: result["vendor_id"])
    return [
        {
            "vendor_id": result["vendor_id"],
            "status": result["status"],
            "price_per_head": (result.get("quote") or {}).get("price_per_head"),
            "advance_pct": (result.get("quote") or {}).get("advance_pct"),
            "flags": ", ".join(result.get("flags", [])) or "-",
        }
        for result in vendors
    ]


def sponsor_rows(results: list[dict]) -> list[dict]:
    sponsors = [result for result in results if result.get("track") == "sponsorship"]
    sponsors.sort(key=lambda result: (-(result.get("committed_inr") or 0), result["cafe_id"]))
    return [
        {
            "cafe_id": result["cafe_id"],
            "cafe_name": result.get("cafe_name", result["cafe_id"]),
            "status": result["status"],
            "offer": result.get("offer_inr"),
            "committed": result.get("committed_inr") or 0,
            "flags": ", ".join(result.get("flags", [])) or "-",
        }
        for result in sponsors
    ]


def supervisor_board(graph, config: dict) -> dict:
    values = graph.get_state(config).values or {}
    return {
        "status": values.get("status", "not started"),
        "decision": values.get("decision", ""),
        "results": values.get("results", []),
        "shortlists": values.get("shortlists", {}),
        "pending": pending_payload(graph, config),
    }


def ledger_board(ledger, event: dict) -> dict:
    return {
        "balance": ledger.balance(),
        "sponsorship_income": ledger.sponsorship_income(),
        "tentative": ledger.tentative(),
        "committed": ledger.committed(),
        "entries": [
            {
                "kind": entry["kind"],
                "track": entry["track"],
                "amount": entry["amount"],
                "note": entry["note"],
                "ref": entry["ref"],
            }
            for entry in ledger.entries()
        ],
    }
