import sqlite3
from contextlib import closing

import pytest

from src.evo_loto.storage import backup, connect


def test_backup_is_consistent_private_and_non_overwriting(tmp_path):
    source = tmp_path / "state.sqlite3"
    output = tmp_path / "backup.sqlite3"
    with closing(connect(source)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("INSERT INTO draws VALUES (1,'2000-10-05','[1,2,3,4,5,6]',7,'{}','fixture','','')")
        db.commit()
        result = backup(db, output)
        assert result["integrity"] == "ok"
        assert output.stat().st_mode & 0o777 == 0o600
        db.execute("INSERT INTO draws VALUES (2,'2000-10-12','[1,2,3,4,5,6]',7,'{}','fixture','','')")
        db.commit()
        with pytest.raises(FileExistsError):
            backup(db, output)
    with closing(sqlite3.connect(output)) as snapshot:
        assert snapshot.execute("SELECT round FROM draws").fetchall() == [(1,)]
        assert snapshot.execute("PRAGMA integrity_check").fetchone() == ("ok",)


@pytest.mark.parametrize("second_round", [2, 3])
def test_maintenance_backup_checks_restored_copy(tmp_path, second_round):
    from pathlib import Path
    from subprocess import run

    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "state.sqlite3"
    snapshot = tmp_path / "backup.sqlite3"
    with closing(connect(source)) as db, db:
        db.executemany("INSERT INTO draws VALUES (?,?,'[1,2,3,4,5,6]',7,'{}','fixture','','')",
                       [(1, "2000-10-05"), (second_round, "2000-10-12")])
    original = source.read_bytes()
    result = run(["bash", "scripts/evo-backup.sh", str(source), str(snapshot)],
                 cwd=root, capture_output=True, text=True)
    assert result.returncode == (0 if second_round == 2 else 1), result.stderr
    assert '"integrity": "ok"' in result.stdout
    assert source.read_bytes() == original
    with closing(sqlite3.connect(snapshot)) as db:
        assert db.execute("SELECT COUNT(*) FROM draws").fetchone() == (2,)
