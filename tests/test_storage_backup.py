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
