"""Part 11: the evaluation harness (F11) and the presentation layer (F12)."""
import json

from src import llm
from src.eval_client import eval_client, label_for
from src.eval_harness import (
    METRIC_ORDER,
    comparable,
    evaluate,
    expectation_problems,
    load_labels,
    load_scenarios,
    macro_f1,
    render_report,
    run_scenario,
)


# ================================================================ F11: scenarios

def test_the_scenario_directory_has_ten_valid_files():
    scenarios = load_scenarios()

    assert len(scenarios) == 10
    assert [scenario["id"] for scenario in scenarios] == [f"{n:02d}" for n in range(1, 11)]
    for scenario in scenarios:
        assert scenario["expect"], scenario["id"]
        assert scenario["vendors"], scenario["id"]
        assert scenario["injected"], scenario["id"]


def test_the_scenarios_inject_every_failure_mode_from_the_prd():
    injected = {scenario["injected"] for scenario in load_scenarios()}

    assert "vendor ghosts twice" in injected
    assert "vendor raises price" in injected
    assert "vendor drops out after quoting" in injected
    assert "contradictory quotes" in injected
    assert "advance over limit" in injected
    assert "all vendors over budget" in injected


def test_the_labelled_set_has_forty_replies_and_all_five_labels():
    items = load_labels()

    assert len(items) == 40
    assert {item["label"] for item in items} == {
        "quote_received", "detail_missing", "price_moved", "declined", "no_response"
    }


def test_the_offline_classifier_matches_the_hand_labels():
    result = macro_f1(load_labels(), client=eval_client())

    assert result["macro_f1"] >= 0.95
    for label, score in result["per_label"].items():
        assert score >= 0.90, label


def test_a_priced_reply_that_mentions_the_menu_is_still_a_quote():
    assert label_for("The vegetarian menu comes to Rs 245 per head.") == "quote_received"


# ================================================================ F11: one scenario

def test_a_scenario_runs_end_to_end_and_closes_under_budget():
    scenario = next(item for item in load_scenarios() if item["id"] == "01")

    summary = run_scenario(scenario)

    assert summary["vendors"]["cat_01"]["status"] == "quoted"
    assert len(summary["shortlist"]) == 3
    assert summary["confirmed"]["vendor_id"] == "cat_02"
    assert summary["confirmed"]["total"] == 19200
    assert summary["within_budget"] is True
    assert summary["before_deadline"] is True
    assert summary["confirmed_day"] == 2
    assert summary["deadline_day"] == 16


def test_a_ghosted_vendor_is_chased_twice_then_dropped():
    scenario = next(item for item in load_scenarios() if item["id"] == "02")

    summary = run_scenario(scenario)

    assert summary["vendors"]["cat_01"]["status"] == "dropped"
    assert summary["vendors"]["cat_01"]["renegotiations"] == 0
    sent_to_cat_01 = [
        message for message in summary["messages"] if message["thread_key"] == "eval-02:cat_01"
    ]
    assert len(sent_to_cat_01) == 3  # outreach plus two chases, never a third


def test_an_advance_over_the_limit_stops_for_the_operator():
    scenario = next(item for item in load_scenarios() if item["id"] == "05")

    summary = run_scenario(scenario)

    assert [entry["vendor_id"] for entry in summary["operator_interrupts"]] == ["cat_04"]
    assert summary["operator_interrupts"][0]["flags"] == ["advance_above_limit"]
    assert summary["vendors"]["cat_04"]["status"] == "approved_exception"


def test_all_vendors_over_budget_leaves_an_empty_shortlist():
    scenario = next(item for item in load_scenarios() if item["id"] == "06")

    summary = run_scenario(scenario)

    assert summary["shortlist"] == []
    assert summary["track_flags"] == ["no_vendors_left"]
    assert summary["confirmed"] is None
    assert summary["within_budget"] is False


# ================================================================ F11: restart

def test_a_restart_changes_no_message_and_no_ledger_row():
    scenario = next(item for item in load_scenarios() if item["id"] == "03")

    control = run_scenario(scenario)
    restarted = run_scenario(scenario, restart=True)

    assert comparable(control) == comparable(restarted)
    assert control["sent"] == restarted["sent"]
    refs = [message["ref"] for message in control["messages"]]
    assert len(refs) == len(set(refs))
    ledger_refs = [entry["ref"] for entry in control["ledger"]]
    assert len(ledger_refs) == len(set(ledger_refs))
    assert expectation_problems(scenario, restarted) == []


# ================================================================ F11: metrics

def test_llm_stats_count_a_call_then_a_hit(make_client):
    client = make_client(json.dumps({"label": "quote_received", "reason": "test"}))

    llm.reset_stats()
    llm.chat("classifier", "system", "a brand new prompt", client=client)
    first = llm.get_stats()
    llm.chat("classifier", "system", "a brand new prompt", client=client)
    second = llm.get_stats()

    assert first == {"calls": 1, "hits": 0}
    assert second == {"calls": 1, "hits": 1}
    llm.reset_stats()
    assert llm.get_stats() == {"calls": 0, "hits": 0}


def test_the_evaluation_reports_all_seven_metrics():
    scenarios = load_scenarios()[:3]

    result = evaluate(scenarios, include_labels=False)

    assert set(result["metrics"]) == set(METRIC_ORDER)
    assert result["metrics"]["restart_survival"] == 1.0
    assert result["metrics"]["llm_calls_per_event"] > 0
    assert result["metrics"]["cache_hit_rate"] == 1.0
    assert all(row["expected"] for row in result["scenarios"])


def test_the_full_offline_evaluation_passes_every_scenario():
    result = evaluate()

    assert len(result["scenarios"]) == 10
    assert all(row["expected"] for row in result["scenarios"])
    assert result["metrics"]["closed_within_budget"] == 0.8
    assert result["metrics"]["closed_before_deadline"] == 0.9
    assert result["metrics"]["restart_survival"] == 1.0
    assert result["metrics"]["classifier_macro_f1"] == 1.0
    assert result["metrics"]["cache_hit_rate"] == 1.0
    assert result["metrics"]["llm_calls_per_event"] < 30


def test_the_report_names_the_metrics_and_every_scenario():
    result = evaluate(load_scenarios()[:2], include_labels=False)

    report = render_report(result)

    for name in METRIC_ORDER:
        assert f"`{name}`" in report
    assert "Happy path" in report
    assert "Ghosted twice" in report
    assert "FAIL" not in report
    assert "| 01 |" in report
