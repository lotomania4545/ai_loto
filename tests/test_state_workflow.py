import csv
import os
import sqlite3
import subprocess
from contextlib import closing
from datetime import datetime, time, timedelta
from pathlib import Path
from random import Random
from shutil import copytree
from zoneinfo import ZoneInfo


def test_state_script_registers_and_resolves_comparison(tmp_path):
    root = Path(__file__).resolve().parents[1]
    remote = tmp_path / "remote.git"
    runner = tmp_path / "runner"
    copytree(root / "src", runner / "src")
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("GIT_", "EVO_")) and key != "DRY_RUN"}

    def command(*args, expected=0, **overrides):
        result = subprocess.run(args, cwd=runner, env={**env, **overrides}, capture_output=True)
        assert result.returncode == expected, (result.stdout, result.stderr)
        return result.stdout

    command("git", "init", "--bare", str(remote))
    command("git", "init")
    command("git", "remote", "add", "origin", str(remote))
    script = str(root / "scripts" / "evo-state.sh")

    def state(action, **overrides):
        return command("bash", script, EVO_ACTION=action, **overrides)

    def report():
        return command("git", "--git-dir", str(remote), "show",
                       "evo-state:REPORT.md").decode("utf-8")

    japan = ZoneInfo("Asia/Tokyo")
    today = datetime.now(japan).date()
    start = today - timedelta(days=64)

    def draw_history(count, skip=None):
        source = tmp_path / "draws.csv"
        rng = Random(43)
        with source.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["round", "date", *(f"n{i}" for i in range(1, 7)), "bonus"])
            for offset in range(count):
                numbers = rng.sample(range(1, 44), 7)
                if offset + 1 != skip:
                    writer.writerow([offset + 1, start + timedelta(days=offset + (offset >= 64)), *numbers])
        return str(source)

    state("data", EVO_DATA_SOURCE=draw_history(64))
    revision = command("git", "--git-dir", str(remote), "rev-parse", "evo-state")
    forecast_file = tmp_path / "forecast.json"
    blocked = state("predict", EVO_DATA_SOURCE=draw_history(65),
                    EVO_LINE_PAYLOAD=str(forecast_file), expected=1)
    assert b'"missing_from_database": [65]' in blocked
    assert not forecast_file.exists()
    deadline = datetime.combine(today, time.max, japan).isoformat()
    predicted = state("predict", EVO_DATA_SOURCE=draw_history(64), DRY_RUN="true",
                      EVO_PREDICTION_DEADLINE=deadline)
    assert b'"round": 65' in predicted
    assert command("git", "--git-dir", str(remote), "rev-parse", "evo-state") == revision

    state("register-comparison", EVO_FIRST_ROUND="65", EVO_COMPARISON_STRATEGY="random",
          EVO_COMPARATOR="coverage")
    assert "未確定。評価開始可能回は第96回" in report()
    incomplete = draw_history(96, skip=70)
    state("data", EVO_DATA_SOURCE=incomplete, expected=1)
    assert "第69回 → 第71回" in report()
    assert "未確定" in report()
    source = draw_history(96)
    state("data", EVO_DATA_SOURCE=source, DRY_RUN="true")
    assert "未確定。評価開始可能回は第96回" in report()
    state("data", EVO_DATA_SOURCE=source)
    assert "第65〜80回、random / coverage。平均一致" in report()
    assert "連続性異常 0件" in report()
    state("data", EVO_DATA_SOURCE=source)

    database = tmp_path / "saved.sqlite3"
    database.write_bytes(command("git", "--git-dir", str(remote), "show",
                                 "evo-state:evo-loto.sqlite3"))
    with closing(sqlite3.connect(database)) as db:
        assert db.execute("SELECT COUNT(*) FROM draws").fetchone() == (96,)
        assert db.execute("SELECT COUNT(*) FROM research_experiments WHERE protocol=?",
                          ("nested-comparison-result-v1",)).fetchone() == (1,)
