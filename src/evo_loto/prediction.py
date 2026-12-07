"""Commit forecasts separately from prospective evaluation."""
import json
import os
from datetime import datetime, timezone
from random import Random
from zoneinfo import ZoneInfo

from .evaluation import match_results, random_tickets
from .models import Model
from .research import ranking
from .storage import canonical, digest, history, now, validate_history


def predict(db, deadline, tickets=5, seed=0, dry_run=False, commit=None):
    if not 1 <= tickets <= 20:
        raise ValueError("tickets must be between 1 and 20")
    cutoff = datetime.fromisoformat(deadline)
    if cutoff.utcoffset() is None:
        raise ValueError("deadline requires a timezone")
    with db:
        db.execute("BEGIN IMMEDIATE")
        draws = history(db)
        if not draws or validate_history(draws):
            raise ValueError("forecast requires continuous chronological draw data")
        target = draws[-1][0] + 1
        existing = db.execute("SELECT payload FROM forecasts WHERE round=?", (target,)).fetchone()
        if existing:
            return json.loads(existing[0])
        current = datetime.now(timezone.utc)
        target_day = cutoff.astimezone(ZoneInfo("Asia/Tokyo")).date()
        if (target_day <= datetime.fromisoformat(draws[-1][1]).date()
                or target_day != current.astimezone(ZoneInfo("Asia/Tokyo")).date()
                or current >= cutoff):
            raise ValueError("deadline must be later today in Japan and after the last draw date")
        if not dry_run and not commit:
            raise ValueError("commit ID required to finalize forecast")
        data_version = digest(draws)
        ranked = ranking(db, data_version, 1)
        if ranked:
            spec, metrics, _ = ranked[0]
            candidates = Model.deserialize(spec).fit([d[2] for d in draws]).predict_candidates(tickets)
        else:
            spec = metrics = None
            candidates = random_tickets(Random(f"{seed}:{target}"), tickets)
        created_at = now()
        if datetime.fromisoformat(created_at) >= cutoff:
            raise ValueError("deadline passed during forecast generation")
        payload = {"round": target, "created_at": created_at, "deadline": cutoff.isoformat(),
                   "tickets": [list(t) for t in candidates], "data_version": data_version,
                   "model": spec, "historical_selection_metrics": metrics, "commit": commit,
                   "verification": "ランダム予測と区別できる予測能力は確認されていません。"}
        if not dry_run:
            db.execute("INSERT INTO forecasts VALUES (?,?,?)", (target, created_at, canonical(payload)))
        return payload


def settle(db):
    count = 0
    with db:
        db.execute("BEGIN IMMEDIATE")
        for draw in history(db):
            row = db.execute("SELECT payload FROM forecasts WHERE round=?", (draw[0],)).fetchone()
            if row:
                forecast = json.loads(row[0])
                deadline = datetime.fromisoformat(forecast["deadline"])
                day = deadline.astimezone(ZoneInfo("Asia/Tokyo")).date().isoformat()
                if draw[1] != day:
                    continue
                result = match_results(forecast["tickets"], draw)
                control = random_tickets(Random(digest(forecast)), len(forecast["tickets"]))
                result["baseline"] = match_results(control, draw)
                count += db.execute("INSERT OR IGNORE INTO outcomes VALUES (?,?,?)",
                                    (draw[0], now(), canonical(result))).rowcount
    return count


def line_notify(message, enabled=False):
    token = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN")
    recipient = os.environ.get("LINE_RECIPIENT_ID")
    if not enabled or not token or not recipient:
        return False
    from urllib.request import Request, urlopen

    request = Request("https://api.line.me/v2/bot/message/push",
                      data=canonical({"to": recipient, "messages": [{"type": "text", "text": message}]
                                      }).encode(),
                      headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    with urlopen(request, timeout=10):
        return True
