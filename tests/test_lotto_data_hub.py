import json
from contextlib import closing
from unittest.mock import patch

import pytest

from src.evo_loto.cli import dispatch, parser
from src.evo_loto.storage import LOTTO_DATA_HUB, connect, history, ingest


def record(draw=1, day="2000-10-05"):
    return {"round": draw, "date": day, "numbers": [7, 4, 2, 8, 12, 1], "bonus": [43]}


def test_hub_ingest_is_idempotent_and_keeps_existing_prize(tmp_path):
    path = tmp_path / "prizes.csv"
    path.write_text("round,date,n1,n2,n3,n4,n5,n6,bonus,prize1\n"
                    "1,2000-10-05,1,2,4,7,8,12,43,1000\n", encoding="utf-8")
    feed = json.dumps([record(2, "2000-10-12"), record()])
    with closing(connect(":memory:")) as db:
        ingest(db, str(path))
        with patch("src.evo_loto.storage.read_source", return_value=feed) as load:
            assert ingest(db, "lotto-data-hub")["inserted"] == 1
            repeat = ingest(db, "lotto-data-hub")
        load.assert_called_with(LOTTO_DATA_HUB)
        assert repeat["inserted"] == repeat["rejected"] == 0
        assert history(db)[0][4]["prize1"] == 1000
        assert history(db)[1][4]["prize1"] is None
        assert db.execute("SELECT source FROM draws WHERE round=2").fetchone() == (LOTTO_DATA_HUB,)


@pytest.mark.parametrize("records", [
    [record(2)],
    [record(), record(3, "2000-10-19")],
    [record(), record(2)],
    [record(), record()],
    [{**record(), "bonus": [True]}],
    [{**record(), "bonus": [1]}],
])
def test_invalid_hub_snapshot_is_not_partially_imported(records):
    with closing(connect(":memory:")) as db:
        with patch("src.evo_loto.storage.read_source", return_value=json.dumps(records)):
            with pytest.raises(ValueError):
                ingest(db, "lotto-data-hub")
        assert history(db) == []
        assert db.execute("SELECT COUNT(*) FROM imports").fetchone() == (0,)


def test_hub_does_not_overwrite_conflicting_existing_result():
    with closing(connect(":memory:")) as db:
        with patch("src.evo_loto.storage.read_source") as load:
            load.return_value = json.dumps([record()])
            ingest(db, "lotto-data-hub")
            load.return_value = json.dumps([{**record(), "bonus": [42]}])
            assert ingest(db, "lotto-data-hub")["rejected"] == 1
        assert history(db)[0][3] == 43


def test_data_update_uses_hub_by_default(monkeypatch):
    for name in ("EVO_DATA_SOURCE", "EVO_CSV_SOURCE", "EVO_VERIFY_SOURCE"):
        monkeypatch.delenv(name, raising=False)
    args = parser().parse_args(["data", "update"])
    with closing(connect(":memory:")) as db:
        with patch("src.evo_loto.storage.read_source", return_value=json.dumps([record()])) as load:
            assert dispatch(db, args)["inserted"] == 1
        load.assert_called_once_with(LOTTO_DATA_HUB)
    monkeypatch.setenv("EVO_CSV_SOURCE", "legacy.csv")
    assert parser().parse_args(["data", "update"]).source == "legacy.csv"
    monkeypatch.setenv("EVO_DATA_SOURCE", "new.csv")
    assert parser().parse_args(["data", "update"]).source == "new.csv"
    assert parser().parse_args(["data", "update", "--source", "explicit.csv"]).source == "explicit.csv"


def test_partial_reference_audit_preserves_database_and_flags_differences(tmp_path):
    import json
    import subprocess
    import sys

    database = tmp_path / "state.sqlite3"
    reference = tmp_path / "reference.csv"
    header = "round,date,n1,n2,n3,n4,n5,n6,bonus\n"
    reference.write_text(header + "1,2000-10-05,1,2,3,4,5,6,7\n2,2000-10-12,1,2,3,4,5,6,7\n")
    with closing(connect(database)) as db:
        ingest(db, str(reference))
    original = database.read_bytes()
    reference.write_text(header + "2,2000-10-12,1,2,3,4,5,6,8\n3,2000-10-19,1,2,3,4,5,6,7\n")
    command = [sys.executable, "-m", "src.evo_loto.cli", "--db", str(database),
               "data", "audit", "--reference", str(reference)]
    result = subprocess.run(command, capture_output=True, check=False)
    assert result.returncode == 1, result.stderr
    assert json.loads(result.stdout)["mismatches"] == [2]
    assert json.loads(result.stdout)["missing_from_database"] == [3]
    reference.write_text(header + "2,2000-10-12,6,5,4,3,2,1,7\n")
    result = subprocess.run(command, capture_output=True, check=True)
    assert json.loads(result.stdout)["matched"] == 1
    assert database.read_bytes() == original


def test_default_hub_audit_flags_rounds_missing_on_either_side(monkeypatch, tmp_path, capsys):
    from src.evo_loto.cli import main

    database = tmp_path / "state.sqlite3"
    records = [record(), record(2, "2000-10-12")]
    with patch("src.evo_loto.storage.read_source", return_value=json.dumps(records)) as load:
        with closing(connect(database)) as db:
            ingest(db, "lotto-data-hub")
        original = database.read_bytes()
        monkeypatch.setattr("sys.argv", ["evo-loto", "--db", str(database), "data", "audit"])
        assert main() == 0
        assert json.loads(capsys.readouterr().out)["matched"] == 2
        load.return_value = json.dumps(records[:1])
        assert main() == 1
        assert json.loads(capsys.readouterr().out)["missing_from_reference"] == [2]
        load.return_value = json.dumps([*records, record(3, "2000-10-19")])
        assert main() == 1
        assert json.loads(capsys.readouterr().out)["missing_from_database"] == [3]
        load.assert_called_with(LOTTO_DATA_HUB)
    assert database.read_bytes() == original


def test_truncated_hub_update_holds_evaluation_until_feed_recovers(tmp_path, monkeypatch, capsys):
    from src.evo_loto import cli

    database = tmp_path / "state.sqlite3"
    output = tmp_path / "report.md"
    records = [record(), record(2, "2000-10-12")]
    with closing(connect(database)) as db:
        with patch("src.evo_loto.storage.read_source", return_value=json.dumps(records)):
            ingest(db, "lotto-data-hub")
    calls = []
    monkeypatch.setattr(cli, "settle", lambda db: calls.append("settled") or 0)
    monkeypatch.setattr(cli, "resolve_ready", lambda db: calls.append("resolved") or [])
    monkeypatch.setattr("sys.argv", ["evo-loto", "--db", str(database), "data", "update",
                                    "--source", "lotto-data-hub"])
    with patch("src.evo_loto.storage.read_source", return_value=json.dumps(records[:1])) as load:
        assert cli.main() == 1
        assert load.call_count == 1
        assert json.loads(capsys.readouterr().out)["missing_from_reference"] == [2]
    assert calls == []
    with closing(connect(database)) as db:
        assert [row[0] for row in history(db)] == [1, 2]
        cli.report(db, output)
    assert "配信元に見つからない保存済みの抽選 1件（第2回）" in output.read_text()
    with patch("src.evo_loto.storage.read_source", return_value=json.dumps(records)):
        assert cli.main() == 0
    assert calls == ["settled", "resolved"]
    with closing(connect(database)) as db:
        cli.report(db, output)
    assert "配信元に見つからない" not in output.read_text()


def test_forecast_blocks_after_truncated_feed_and_recovers(tmp_path):
    from datetime import datetime, time
    from zoneinfo import ZoneInfo

    from src.evo_loto.prediction import predict

    database = tmp_path / "state.sqlite3"
    records = [record(), record(2, "2000-10-12")]
    japan = ZoneInfo("Asia/Tokyo")
    today = datetime.now(japan).date()
    deadline = datetime.combine(today, time.max, japan).isoformat()
    with closing(connect(database)) as db:
        with patch("src.evo_loto.storage.read_source", return_value=json.dumps(records)) as load:
            ingest(db, "lotto-data-hub")
            forecast = predict(db, deadline, commit="test")
            load.return_value = json.dumps(records[:1])
            ingest(db, "lotto-data-hub")
            with pytest.raises(ValueError, match="draw import anomalies"):
                predict(db, deadline, commit="test")
            load.return_value = json.dumps(records)
            ingest(db, "lotto-data-hub")
            assert predict(db, deadline, commit="test") == forecast
        assert db.execute("SELECT COUNT(*) FROM forecasts").fetchone() == (1,)
