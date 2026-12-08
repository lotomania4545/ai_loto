"""Read-only export of research evaluations as typed Parquet records."""
import os
import sqlite3
import tempfile
from contextlib import closing
from importlib import import_module
from pathlib import Path

PARQUET_VERSION = "evo-loto-evaluations-v1"
MAX_ROWS = 100_000
MAX_BYTES = 64 * 1024 * 1024
BATCH_ROWS = 512
COLUMNS = ("data_version", "scope_json", "cursor", "hypothesis_id", "rung", "stage",
           "start_round", "end_round", "mean_hits", "fitness", "worker_seconds", "compute_month",
           "hypothesis_json", "metrics_json")

TRIALS = """
    SELECT version,scope,cursor,model_id,NULL,COALESCE(json_extract(metrics,'$.stage'),'duplicate'),
           COALESCE(json_extract(metrics,'$.start_round'),json_extract(metrics,'$.screen.start_round')),
           COALESCE(json_extract(metrics,'$.end_round'),json_extract(metrics,'$.screen.end_round')),
           COALESCE(json_extract(metrics,'$.mean'),json_extract(metrics,'$.screen.mean')),
           json_extract(metrics,'$.fitness'),seconds,month,hypothesis,metrics
    FROM trials WHERE (? IS NULL OR version=?)
"""

RUNGS = """
    SELECT r.version,r.scope,r.cursor,t.model_id,r.rung,
           COALESCE(json_extract(r.metrics,'$.stage'),'halving_rung'),
           json_extract(r.metrics,'$.start_round'),json_extract(r.metrics,'$.end_round'),
           json_extract(r.metrics,'$.mean'),json_extract(r.metrics,'$.fitness'),
           r.seconds,r.month,t.hypothesis,r.metrics
    FROM halving_rungs r JOIN trials t USING(version,scope,cursor)
    WHERE (? IS NULL OR r.version=?)
"""


def export_evaluations(database: Path, output: Path, *, data_version=None, max_rows=MAX_ROWS):
    if not database.is_file():
        raise ValueError("Parquet export requires an existing SQLite database")
    if not 1 <= max_rows <= MAX_ROWS:
        raise ValueError(f"Parquet export row limit must be between 1 and {MAX_ROWS}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"export already exists: {output}")
    try:
        arrow = import_module("pyarrow")
        parquet = import_module("pyarrow.parquet")
    except ModuleNotFoundError as exc:
        raise ValueError("Parquet export requires the optional PyArrow dependency") from exc

    types = (arrow.string(), arrow.string(), arrow.int64(), arrow.string(),
             arrow.int64(), arrow.string(), arrow.int64(), arrow.int64(),
             arrow.float64(), arrow.float64(), arrow.float64(), arrow.string(),
             arrow.string(), arrow.string())
    schema = arrow.schema(list(zip(COLUMNS, types, strict=True)),
                          metadata={b"evo_loto_schema": PARQUET_VERSION.encode()})
    with (tempfile.TemporaryDirectory(prefix=".evo-parquet-", dir=output.parent) as directory,
          closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db):
        db.execute("BEGIN")
        tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "trials" not in tables:
            raise ValueError("SQLite database does not contain research evaluations")
        query = TRIALS
        args: tuple[str | None, ...] = (data_version, data_version)
        if "halving_rungs" in tables:
            query += " UNION ALL " + RUNGS
            args += (data_version, data_version)
        records = db.execute(query + " ORDER BY 1,2,3,5 LIMIT ?", (*args, max_rows + 1))
        staging = Path(directory) / "evaluations.parquet"
        count = 0
        with parquet.ParquetWriter(staging, schema, compression="zstd") as writer:
            while rows := records.fetchmany(BATCH_ROWS):
                count += len(rows)
                if count > max_rows:
                    raise ValueError("Parquet row limit exceeded; select a data version or raise --max-rows")
                table = arrow.Table.from_pylist(
                    [dict(zip(COLUMNS, row, strict=True)) for row in rows], schema=schema)
                writer.write_table(table)
                if staging.stat().st_size > MAX_BYTES:
                    raise ValueError("Parquet export exceeds the 64 MiB size limit")
        size = staging.stat().st_size
        if size > MAX_BYTES or parquet.ParquetFile(staging).metadata.num_rows != count:
            raise ValueError("Parquet export failed size or row-count verification")
        staging.chmod(0o600)
        os.link(staging, output)
    return {"parquet": str(output), "schema": PARQUET_VERSION, "rows": count, "bytes": size,
            "data_version": data_version}
