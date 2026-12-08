"""Transactional draw, research and forecast storage."""
import csv
import hashlib
import io
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from src.utils.helpers import validate_numbers


LOTTO_DATA_HUB = "https://raw.githubusercontent.com/tk030-lotto/lotto-data-hub/main/data/loto6.json"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def connect(path):
    db = sqlite3.connect(path, timeout=30)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS draws (
            round INTEGER PRIMARY KEY, day TEXT NOT NULL, numbers TEXT NOT NULL,
            bonus INTEGER NOT NULL, prizes TEXT NOT NULL, source TEXT NOT NULL,
            checksum TEXT NOT NULL, fetched_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS imports (
            id INTEGER PRIMARY KEY, source TEXT, version TEXT, created_at TEXT,
            inserted INTEGER, rejected INTEGER);
        CREATE TABLE IF NOT EXISTS import_feed_omissions (
            import_id INTEGER PRIMARY KEY REFERENCES imports(id), rounds TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS quarantine (
            checksum TEXT PRIMARY KEY, source TEXT, payload TEXT, reason TEXT);
        CREATE TABLE IF NOT EXISTS trials (
            version TEXT, scope TEXT, cursor INTEGER, hypothesis TEXT, model_id TEXT,
            metrics TEXT, seconds REAL, month TEXT,
            PRIMARY KEY(version, scope, cursor));
        CREATE INDEX IF NOT EXISTS trials_model ON trials(version, model_id);
        CREATE TABLE IF NOT EXISTS optimizer_cohorts (
            version TEXT NOT NULL, scope TEXT NOT NULL, boundary INTEGER NOT NULL, payload TEXT NOT NULL,
            PRIMARY KEY(version, scope, boundary));
        CREATE TABLE IF NOT EXISTS halving_rungs (
            version TEXT NOT NULL, scope TEXT NOT NULL, cursor INTEGER NOT NULL,
            rung INTEGER NOT NULL CHECK(rung IN (1,2)), metrics TEXT NOT NULL,
            seconds REAL NOT NULL, month TEXT NOT NULL,
            PRIMARY KEY(version, scope, cursor, rung));
        CREATE INDEX IF NOT EXISTS halving_rungs_month ON halving_rungs(month);
        CREATE TABLE IF NOT EXISTS forecasts (
            round INTEGER PRIMARY KEY, created_at TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS outcomes (
            round INTEGER PRIMARY KEY, evaluated_at TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS competitions (
            id INTEGER PRIMARY KEY, start_round INTEGER NOT NULL UNIQUE, end_round INTEGER NOT NULL,
            registered_at TEXT NOT NULL, candidate TEXT NOT NULL, incumbent TEXT,
            decision TEXT, decided_at TEXT);
        CREATE TRIGGER IF NOT EXISTS competition_registration BEFORE UPDATE ON competitions
            WHEN new.id != old.id OR new.start_round != old.start_round
                OR new.end_round != old.end_round OR new.registered_at != old.registered_at
                OR new.candidate != old.candidate OR new.incumbent IS NOT old.incumbent
                OR old.decision IS NOT NULL
            BEGIN SELECT RAISE(ABORT, 'immutable competition registration or decision'); END;
        CREATE TRIGGER IF NOT EXISTS competition_delete BEFORE DELETE ON competitions
            BEGIN SELECT RAISE(ABORT, 'immutable competition'); END;
        CREATE TABLE IF NOT EXISTS research_experiments (
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, protocol TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TRIGGER IF NOT EXISTS nested_comparison_replace BEFORE INSERT ON research_experiments
            WHEN EXISTS (SELECT 1 FROM research_experiments WHERE id=new.id
                AND protocol IN ('nested-comparison-plan-v1', 'nested-comparison-result-v1'))
            BEGIN SELECT RAISE(IGNORE); END;
        CREATE TRIGGER IF NOT EXISTS nested_comparison_update BEFORE UPDATE ON research_experiments
            WHEN old.protocol IN ('nested-comparison-plan-v1', 'nested-comparison-result-v1')
            BEGIN SELECT RAISE(ABORT, 'immutable nested comparison'); END;
        CREATE TRIGGER IF NOT EXISTS nested_comparison_delete BEFORE DELETE ON research_experiments
            WHEN old.protocol IN ('nested-comparison-plan-v1', 'nested-comparison-result-v1')
            BEGIN SELECT RAISE(ABORT, 'immutable nested comparison'); END;
        CREATE TABLE IF NOT EXISTS holdouts (
            start_round INTEGER NOT NULL, end_round INTEGER NOT NULL, created_at TEXT NOT NULL,
            model_id TEXT NOT NULL, version TEXT NOT NULL, metrics TEXT NOT NULL,
            PRIMARY KEY(start_round, end_round));
        CREATE TRIGGER IF NOT EXISTS forecast_insert BEFORE INSERT ON forecasts
            WHEN EXISTS (SELECT 1 FROM forecasts WHERE round=NEW.round)
            BEGIN SELECT RAISE(ABORT, 'immutable forecast'); END;
        CREATE TRIGGER IF NOT EXISTS forecast_update BEFORE UPDATE ON forecasts
            BEGIN SELECT RAISE(ABORT, 'immutable forecast'); END;
        CREATE TRIGGER IF NOT EXISTS forecast_delete BEFORE DELETE ON forecasts
            BEGIN SELECT RAISE(ABORT, 'immutable forecast'); END;
    """)
    db.execute("PRAGMA recursive_triggers = ON")
    return db


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_source(source):
    limit = 8 * 1024 * 1024
    if source.startswith("https://"):
        url = urlsplit(source)
        if not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("HTTPS data URL must have no credentials, query or fragment")
        stream = build_opener(NoRedirect).open(source, timeout=20)
    elif "://" in source:
        raise ValueError("only a local file or HTTPS data URL is supported")
    else:
        stream = open(source, "rb")
    with stream:
        content = stream.read(limit + 1)
    if len(content) > limit:
        raise ValueError("data feed exceeds 8 MiB")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("cp932")


def normalize(row):
    draw = int(row["round"])
    day = date.fromisoformat(row["date"]).isoformat()
    numbers = sorted(int(row[f"n{i}"]) for i in range(1, 7))
    bonus = int(row["bonus"])
    if draw < 1 or not validate_numbers(numbers) or bonus in numbers or not 1 <= bonus <= 43:
        raise ValueError("invalid draw number, main numbers or bonus")
    optional = [f"{kind}{i}" for kind in ("winners", "prize") for i in range(1, 6)]
    optional.append("carryover")
    prizes = {key: int(row[key]) if row.get(key) else None for key in optional}
    if any(value is not None and value < 0 for value in prizes.values()):
        raise ValueError("negative monetary or winner field")
    return draw, day, numbers, bonus, prizes


def history(db):
    return [(r, d, tuple(json.loads(n)), b, json.loads(p))
            for r, d, n, b, p in db.execute(
                "SELECT round, day, numbers, bonus, prizes FROM draws ORDER BY round")]


def version(db):
    return digest(history(db))


def hub_rows(content):
    """Adapt the Lotto Data Hub full-history JSON contract to normalized CSV fields."""
    records = json.loads(content)
    if not isinstance(records, list) or not records:
        raise ValueError("lotto-data-hub must contain a nonempty array of draws")
    rows = []
    draws: list[tuple] = []
    for item in records:
        if not isinstance(item, dict):
            raise ValueError("lotto-data-hub draw must be an object")
        draw, day = item.get("round"), item.get("date")
        numbers, bonus = item.get("numbers"), item.get("bonus")
        if (type(draw) is not int or not isinstance(day, str)
                or not isinstance(numbers, list) or len(numbers) != 6
                or not isinstance(bonus, list) or len(bonus) != 1
                or any(type(n) is not int for n in numbers + bonus)):
            raise ValueError("invalid lotto-data-hub draw schema")
        row = {"round": draw, "date": day, "bonus": bonus[0]}
        row.update({f"n{i}": n for i, n in enumerate(numbers, 1)})
        draws.append(normalize(row))
        rows.append(row)
    draws.sort(key=lambda draw: draw[0])
    if draws[0][0] != 1 or validate_history(draws):
        raise ValueError("lotto-data-hub history must start at round 1 and be continuous")
    return rows


def source_rows(location):
    if location == "lotto-data-hub":
        location = LOTTO_DATA_HUB
    required = {"round", "date", "bonus", *(f"n{i}" for i in range(1, 7))}
    content = read_source(location)
    if location == LOTTO_DATA_HUB:
        return hub_rows(content)
    reader = csv.DictReader(io.StringIO(content))
    fields = reader.fieldnames or []
    if not required.issubset(fields) or len(fields) != len(set(fields)):
        raise ValueError("CSV header must include round,date,n1..n6,bonus")
    return list(reader)


def audit_draws(db, source, *, require_latest=False):
    stored = {number: (day, tuple(sorted(numbers)), bonus)
              for number, day, numbers, bonus, _ in history(db)}
    reference: dict[int, tuple] = {}
    for row in source_rows(source):
        if None in row:
            raise ValueError("unexpected extra CSV column")
        number, day, numbers, bonus, _ = normalize(row)
        record = (day, tuple(sorted(numbers)), bonus)
        if number in reference and reference[number] != record:
            raise ValueError("conflicting verification rows")
        reference[number] = record
    if not reference:
        raise ValueError("verification source contains no draws")
    missing = sorted(reference.keys() - stored.keys())
    mismatches = sorted(number for number in reference.keys() & stored.keys()
                        if reference[number] != stored[number])
    full_history = source in ("lotto-data-hub", LOTTO_DATA_HUB)
    missing_from_reference = sorted(stored.keys() - reference.keys()) if full_history else []
    latest_stored = max(stored, default=None)
    if (require_latest and not full_history and latest_stored is not None
            and latest_stored not in reference):
        missing_from_reference.append(latest_stored)
    return {"reference_draws": len(reference), "matched": len(reference) - len(missing) - len(mismatches),
            "first_round": min(reference), "last_round": max(reference),
            "missing_from_database": missing, "mismatches": mismatches,
            "missing_from_reference": missing_from_reference,
            "rejected": len(missing) + len(mismatches) + len(missing_from_reference)}


def ingest(db, source, verification=None):
    if source == "lotto-data-hub":
        source = LOTTO_DATA_HUB
    if verification == "lotto-data-hub":
        verification = LOTTO_DATA_HUB
    supplied = source_rows(source)
    reference: dict[int, tuple] = {}
    if verification:
        for row in source_rows(verification):
            record = normalize(row)
            if record[0] in reference and reference[record[0]] != record:
                raise ValueError("conflicting verification rows")
            reference[record[0]] = record
    inserted = rejected = 0
    with db:
        db.execute("BEGIN IMMEDIATE")
        for row in supplied:
            try:
                if None in row:
                    raise ValueError("unexpected extra CSV column")
                record = normalize(row)
                draw, day, numbers, bonus, prizes = record
                if verification and (draw not in reference or reference[draw][:4] != record[:4]):
                    raise ValueError("missing or different verification record")
                checksum = digest(record)
                existing = db.execute(
                    "SELECT day, numbers, bonus, checksum FROM draws WHERE round=?", (draw,)
                ).fetchone()
                if existing and existing[3] != checksum:
                    # The hub omits prize fields. Matching draws must keep existing prize data.
                    if source != LOTTO_DATA_HUB or existing[:3] != (day, canonical(numbers), bonus):
                        raise ValueError("conflicts with stored round")
                changed = db.execute(
                    "INSERT OR IGNORE INTO draws VALUES (?,?,?,?,?,?,?,?)",
                    (draw, day, canonical(numbers), bonus, canonical(prizes),
                     source, checksum, now())).rowcount
                inserted += changed
            except (ValueError, TypeError, KeyError) as exc:
                rejected += 1
                payload = canonical({str(key): value for key, value in row.items()})
                db.execute("INSERT OR IGNORE INTO quarantine VALUES (?,?,?,?)",
                           (digest([source, payload]), source, payload, str(exc)))
        current = version(db)
        imported = db.execute(
            "INSERT INTO imports(source,version,created_at,inserted,rejected) VALUES (?,?,?,?,?)",
            (source, current, now(), inserted, rejected))
        omitted = []
        if source == LOTTO_DATA_HUB:
            latest_supplied = max(int(row["round"]) for row in supplied)
            omitted = [number for number, in db.execute(
                "SELECT round FROM draws WHERE round>? ORDER BY round", (latest_supplied,))]
            if omitted:
                db.execute("INSERT INTO import_feed_omissions VALUES (?,?)",
                           (imported.lastrowid, canonical(omitted)))
    return {"inserted": inserted, "rejected": rejected, "version": current,
            "missing_from_reference": omitted}


def validate_history(draws):
    return [(a[0], b[0]) for a, b in zip(draws, draws[1:])
            if b[0] != a[0] + 1 or b[1] <= a[1]]


def backup(db, output: Path):
    """Write a checked SQLite snapshot without replacing an existing file."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"backup already exists: {output}")
    with tempfile.TemporaryDirectory(prefix=".evo-backup-", dir=output.parent) as directory:
        staging = Path(directory) / "snapshot.sqlite3"
        with closing(sqlite3.connect(staging)) as target:
            db.backup(target)
            checks = target.execute("PRAGMA integrity_check").fetchall()
            if checks != [("ok",)]:
                raise ValueError("SQLite backup failed the integrity check")
        staging.chmod(0o600)
        # Publishing via a hard link is atomic and fails if another process won the path.
        os.link(staging, output)
    return {"backup": str(output), "bytes": output.stat().st_size, "integrity": "ok"}
