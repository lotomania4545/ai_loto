import json
from contextlib import closing
from datetime import date
from hashlib import sha256

import pytest

from src.evo_loto.parquet_export import COLUMNS, PARQUET_VERSION, export_evaluations
from src.evo_loto.research import run
from src.evo_loto.storage import connect, version
from tests.test_prospective_research import load_draws

parquet = pytest.importorskip("pyarrow.parquet")


def test_export_matches_sqlite_trials_and_rungs(tmp_path):
    path = tmp_path / "research #1.sqlite3"
    with closing(connect(path)) as db:
        load_draws(db, date(2026, 1, 1))
        run(db, strategy="grid", allocation="halving", budget=8)
        current = version(db)
        trials = dict(db.execute("SELECT cursor, metrics FROM trials"))
        rungs = {(cursor, rung): metrics for cursor, rung, metrics in db.execute(
            "SELECT cursor,rung,metrics FROM halving_rungs")}
    previous = sha256(path.read_bytes()).digest()
    output = tmp_path / "evaluations.parquet"
    result = export_evaluations(path, output, data_version=current, max_rows=14)
    table = parquet.read_table(output)
    assert table.column_names == list(COLUMNS)
    assert table.schema.metadata[b"evo_loto_schema"].decode() == PARQUET_VERSION
    assert result["rows"] == table.num_rows == 14
    assert output.stat().st_mode & 0o777 == 0o600
    for row in table.to_pylist():
        cursor, rung = row["cursor"], row["rung"]
        original = trials[cursor] if rung is None else rungs[cursor, rung]
        assert row["data_version"] == current
        assert row["metrics_json"] == original
        assert json.loads(row["hypothesis_json"])["hypothesis_id"] == row["hypothesis_id"]
    assert sha256(path.read_bytes()).digest() == previous
    with pytest.raises(FileExistsError):
        export_evaluations(path, output)


def test_row_limit_leaves_no_partial_export_and_filter_can_be_empty(tmp_path):
    path = tmp_path / "research.sqlite3"
    with closing(connect(path)) as db:
        load_draws(db, date(2026, 1, 1))
        run(db, budget=2)
    output = tmp_path / "evaluations.parquet"
    with pytest.raises(ValueError, match="row limit exceeded"):
        export_evaluations(path, output, max_rows=1)
    assert not output.exists()
    assert not list(tmp_path.glob(".evo-parquet-*"))
    assert export_evaluations(path, output, data_version="missing")["rows"] == 0
    assert parquet.read_table(output).num_rows == 0
