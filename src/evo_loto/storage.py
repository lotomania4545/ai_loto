"""Transactional draw, research and forecast storage."""
import csv
import hashlib
import io
import json
import sqlite3
from datetime import date, datetime, timezone
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from src.utils.helpers import validate_numbers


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
        CREATE TABLE IF NOT EXISTS quarantine (
            checksum TEXT PRIMARY KEY, source TEXT, payload TEXT, reason TEXT);
        CREATE TABLE IF NOT EXISTS trials (
            version TEXT, scope TEXT, cursor INTEGER, hypothesis TEXT, model_id TEXT,
            metrics TEXT, seconds REAL, month TEXT,
            PRIMARY KEY(version, scope, cursor));
        CREATE INDEX IF NOT EXISTS trials_model ON trials(version, model_id);
        CREATE TABLE IF NOT EXISTS forecasts (
            round INTEGER PRIMARY KEY, created_at TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS outcomes (
            round INTEGER PRIMARY KEY, evaluated_at TEXT NOT NULL, payload TEXT NOT NULL);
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
            raise ValueError("HTTPS CSV URL must have no credentials, query or fragment")
        stream = build_opener(NoRedirect).open(source, timeout=20)
    elif "://" in source:
        raise ValueError("only a local file or HTTPS CSV is supported")
    else:
        stream = open(source, "rb")
    with stream:
        content = stream.read(limit + 1)
    if len(content) > limit:
        raise ValueError("CSV exceeds 8 MiB")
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


def ingest(db, source, verification=None):
    required = {"round", "date", "bonus", *(f"n{i}" for i in range(1, 7))}

    def rows(location):
        reader = csv.DictReader(io.StringIO(read_source(location)))
        fields = reader.fieldnames or []
        if not required.issubset(fields) or len(fields) != len(set(fields)):
            raise ValueError("CSV header must include round,date,n1..n6,bonus")
        return list(reader)

    supplied = rows(source)
    reference: dict[int, tuple] = {}
    if verification:
        for row in rows(verification):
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
                existing = db.execute("SELECT checksum FROM draws WHERE round=?", (draw,)).fetchone()
                if existing and existing[0] != checksum:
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
        db.execute("INSERT INTO imports(source,version,created_at,inserted,rejected) VALUES (?,?,?,?,?)",
                   (source, current, now(), inserted, rejected))
    return {"inserted": inserted, "rejected": rejected, "version": current}


def validate_history(draws):
    return [(a[0], b[0]) for a, b in zip(draws, draws[1:])
            if b[0] != a[0] + 1 or b[1] <= a[1]]
