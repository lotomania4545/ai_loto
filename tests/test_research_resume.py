import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from datetime import date

import pytest

from src.evo_loto.research import run
from src.evo_loto.storage import connect
from tests.test_prospective_research import load_draws


def evaluated_rows(db):
    rows = []
    for cursor, spec, scores in db.execute("SELECT cursor,hypothesis,metrics FROM trials ORDER BY cursor"):
        hypothesis = json.loads(spec)
        hypothesis.pop("created_at")
        rows.append((cursor, hypothesis, scores))
    return rows


def test_evolution_matches_across_worker_counts_and_partial_generation(tmp_path):
    with closing(connect(tmp_path / "whole.sqlite3")) as whole, closing(connect(":memory:")) as split:
        for db in (whole, split):
            load_draws(db, date(2026, 1, 1))
        run(whole, seed=27, budget=17, workers=3, evolve=True)
        run(split, seed=27, budget=11, evolve=True)
        run(split, seed=27, budget=6, evolve=True)
        assert evaluated_rows(whole) == evaluated_rows(split)
        assert any(spec["parent_hypothesis_ids"] for _, spec, _ in evaluated_rows(whole)[8:])


@pytest.mark.parametrize("stop_signal", [signal.SIGTERM, signal.SIGKILL])
def test_interrupt_then_resume(tmp_path, stop_signal):
    path = tmp_path / "research.sqlite3"
    with closing(connect(path)) as db:
        load_draws(db, date(2026, 1, 1))
        cli = [sys.executable, "-m", "src.evo_loto.cli", "--db", os.fspath(path)]
        with subprocess.Popen([*cli, "research", "run", "--budget", "500", "--workers", "2"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
            start = time.monotonic()
            try:
                while db.execute("SELECT COUNT(*) FROM trials").fetchone()[0] < 2:
                    assert process.poll() is None
                    assert time.monotonic() - start < 15
                    time.sleep(0.02)
                process.send_signal(stop_signal)
                stdout, stderr = process.communicate(timeout=15)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
        cursor = db.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
        if stop_signal == signal.SIGTERM:
            assert process.returncode == 0, stderr
            checkpoint = json.loads(stdout)
            assert checkpoint["stop"] == "interrupted"
            assert checkpoint["cursor"] == cursor
        else:
            assert process.returncode == -signal.SIGKILL, stderr
        assert 2 <= cursor < 500
        resumed = subprocess.run([*cli, "research", "resume", "--budget", "3"],
                                 capture_output=True, text=True, timeout=15, check=True)
        assert json.loads(resumed.stdout)["cursor"] == cursor + 3
        assert [row[0] for row in evaluated_rows(db)] == list(range(cursor + 3))
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
