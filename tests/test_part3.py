import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.graph import build_graph
from src.mock_vendor import get_reply
from src.offline_client import offline_client
from src.persistence import open_checkpointer
from src.runner import run_event, run_or_resume, thread_config
from src.state import new_thread

ALL = ["cat_01", "cat_02", "cat_03", "cat_04", "cat_05"]
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SimulatedCrash(Exception):
    pass


def open_graph(db_path, vendor=get_reply):
    saver = open_checkpointer(str(db_path))
    return build_graph(client=offline_client(), vendor=vendor, checkpointer=saver), saver


def crash_on_call(number):
    """A vendor that works until its Nth contact, then raises, like a process dying."""
    seen = {"calls": 0}

    def vendor(vendor_id, kind, round_no):
        seen["calls"] += 1
        if seen["calls"] == number:
            raise SimulatedCrash()
        return get_reply(vendor_id, kind, round_no)

    return vendor


def test_a_finished_thread_is_saved(tmp_path):
    graph, saver = open_graph(tmp_path / "t.db")
    config = thread_config("test-event", "cat_01")
    how, state = run_or_resume(graph, config, new_thread("cat_01"))
    assert how == "started"
    saved = graph.get_state(config).values
    assert saved["status"] == "quoted"
    assert saved["log"] == state["log"]
    saver.conn.close()


def test_crash_then_resume_gives_the_same_result_as_an_uninterrupted_run(tmp_path):
    graph, saver = open_graph(tmp_path / "clean.db")
    _, baseline = run_or_resume(graph, thread_config("e", "cat_02"), new_thread("cat_02"))
    saver.conn.close()

    graph, saver = open_graph(tmp_path / "crash.db", vendor=crash_on_call(2))
    config = thread_config("e", "cat_02")
    with pytest.raises(SimulatedCrash):
        run_or_resume(graph, config, new_thread("cat_02"))
    saver.conn.close()  # the "process" is gone

    graph, saver = open_graph(tmp_path / "crash.db")  # restart: new graph, same database
    how, resumed = run_or_resume(graph, config, new_thread("cat_02"))
    saver.conn.close()

    assert how == "resumed"
    assert resumed["log"] == baseline["log"]  # nothing lost, nothing duplicated
    assert resumed["status"] == baseline["status"] == "quoted"


def test_finished_threads_are_skipped_not_rerun(tmp_path):
    graph, saver = open_graph(tmp_path / "t.db")
    run_event(graph, "e", ALL)
    second = run_event(graph, "e", ALL)
    saver.conn.close()
    assert {how for how, _ in second.values()} == {"skipped"}


def test_restart_resumes_the_unfinished_thread_and_skips_the_finished_one(tmp_path):
    graph, saver = open_graph(tmp_path / "t.db", vendor=crash_on_call(4))
    with pytest.raises(SimulatedCrash):
        run_event(graph, "e", ALL)  # dies in cat_02, after cat_01 finished
    saver.conn.close()

    graph, saver = open_graph(tmp_path / "t.db")
    results = run_event(graph, "e", ALL)
    saver.conn.close()

    assert results["cat_01"][0] == "skipped"
    assert results["cat_02"][0] == "resumed"
    assert [results[v][0] for v in ("cat_03", "cat_04", "cat_05")] == ["started"] * 3
    assert {v: results[v][1]["status"] for v in ALL} == {
        "cat_01": "quoted", "cat_02": "quoted", "cat_03": "quoted",
        "cat_04": "quoted", "cat_05": "dropped",
    }


def test_threads_are_kept_apart_by_thread_id(tmp_path):
    graph, saver = open_graph(tmp_path / "t.db")
    run_event(graph, "e", ["cat_01", "cat_05"])
    first = graph.get_state(thread_config("e", "cat_01")).values
    second = graph.get_state(thread_config("e", "cat_05")).values
    saver.conn.close()
    assert (first["status"], second["status"]) == ("quoted", "dropped")
    assert all(entry.startswith("cat_01:") for entry in first["log"])


def run_demo(cwd, db, *extra):
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}
    return subprocess.run(
        [sys.executable, "-m", "scripts.crash_demo", "--offline", "--db", str(db), *extra],
        cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8",
    )


def results_of(output):
    lines = [line for line in output.splitlines() if line.startswith("RESULT")]
    return sorted(" ".join(line.split()[:3]) for line in lines)


def test_a_really_killed_process_loses_nothing(tmp_path):
    clean = run_demo(tmp_path, tmp_path / "clean.db")
    assert clean.returncode == 0

    killed = run_demo(tmp_path, tmp_path / "kill.db", "--crash-after", "4")
    assert killed.returncode != 0
    assert "RESULT" not in killed.stdout  # it died before finishing

    restarted = run_demo(tmp_path, tmp_path / "kill.db")
    assert restarted.returncode == 0
    assert results_of(restarted.stdout) == results_of(clean.stdout)
