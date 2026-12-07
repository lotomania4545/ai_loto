"""Commit forecasts separately from prospective evaluation."""
import json
import os
from datetime import datetime, timezone
from random import Random
from zoneinfo import ZoneInfo

from . import champion
from .calibration import CALIBRATION_PROTOCOL, UNIFORM, ProbabilityEvaluation, warm_up
from .ensemble import Ensemble, load_model, validate_size
from .evaluation import match_results, random_tickets
from .research import eligible_history, ranking
from .storage import canonical, digest, history, now, validate_history


def predict(db, deadline, tickets=5, seed=0, dry_run=False, commit=None, ensemble_members=0):
    validate_size(ensemble_members)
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
        ranked = ranking(db, data_version, 10)
        promoted = champion.current(db)
        ensemble_spec = (Ensemble([entry[0] for entry in ranked[:ensemble_members]]).serialize()
                         if ensemble_members and len(ranked) >= ensemble_members else None)
        challengers = [(ensemble_spec, {}, 0.), *ranked] if ensemble_spec else ranked
        competition = champion.active(db, target, challengers, dry_run)
        metrics = ranked[0][1] if ranked and not (promoted or ensemble_spec) else None
        spec = promoted or ensemble_spec or (ranked[0][0] if ranked else None)
        prior = [draw[2] for draw in draws]

        def tickets_for(model, count):
            return load_model(model).fit(prior).predict_candidates(count)

        control = random_tickets(Random(f"control-v1:{seed}:{target}"), tickets)
        candidates = tickets_for(spec, tickets) if spec else random_tickets(
            Random(f"{seed}:{target}"), tickets)
        pre_registered = None
        if competition:
            identifier, challenger, incumbent = competition
            pre_registered = {"id": identifier, "candidate": list(tickets_for(challenger, 1)[0]),
                              "incumbent": list(tickets_for(incumbent, 1)[0]) if incumbent else None}
        calibration_history = eligible_history(db, draws)
        probabilities = [UNIFORM] * 43
        training_rounds = 0
        if spec and calibration_history:
            model = load_model(spec)
            calibrator = warm_up(model, calibration_history, len(calibration_history))
            scores = model.fit([draw[2] for draw in calibration_history]).predict_scores()
            probabilities = calibrator.probabilities(scores)
            training_rounds = calibrator.training_rounds
        created_at = now()
        if datetime.fromisoformat(created_at) >= cutoff:
            raise ValueError("deadline passed during forecast generation")
        payload = {"round": target, "created_at": created_at, "deadline": cutoff.isoformat(),
                   "tickets": [list(t) for t in candidates], "data_version": data_version,
                   "model": spec, "historical_selection_metrics": metrics, "commit": commit,
                   "control_tickets": [list(ticket) for ticket in control],
                   "marginals": {"protocol": CALIBRATION_PROTOCOL, "training_rounds": training_rounds,
                                 "main_number_probabilities": probabilities},
                   "competition": pre_registered,
                   "verification": ("前向き評価の昇格基準を満たした Champion を使用。"
                                    if promoted else
                                    "ランダム予測と区別できる予測能力は確認されていません。")}
        if not dry_run:
            db.execute("INSERT INTO forecasts VALUES (?,?,?)", (target, created_at, canonical(payload)))
        return payload


def settle(db):
    count = 0
    with db:
        db.execute("BEGIN IMMEDIATE")
        draws = history(db)
        for draw in draws:
            row = db.execute("SELECT payload FROM forecasts WHERE round=?", (draw[0],)).fetchone()
            if row:
                forecast = json.loads(row[0])
                deadline = datetime.fromisoformat(forecast["deadline"])
                day = deadline.astimezone(ZoneInfo("Asia/Tokyo")).date().isoformat()
                if draw[1] != day:
                    continue
                result = match_results(forecast["tickets"], draw)
                control = forecast.get("control_tickets")
                if control is None:
                    control = random_tickets(Random(digest(forecast)), len(forecast["tickets"]))
                result["baseline"] = match_results(control, draw)
                marginals = forecast.get("marginals")
                if marginals and marginals["protocol"] == CALIBRATION_PROTOCOL:
                    metrics = ProbabilityEvaluation()
                    metrics.add(marginals["main_number_probabilities"], draw[2])
                    result["probability_metrics"] = metrics.summary()
                competition = forecast.get("competition")
                if competition:
                    actual = set(draw[2])
                    result["competition"] = {
                        "id": competition["id"],
                        "candidate": len(actual.intersection(competition["candidate"])),
                        "baseline": result["baseline"]["hits"][0],
                        "incumbent": (len(actual.intersection(competition["incumbent"]))
                                      if competition["incumbent"] else None),
                    }
                count += db.execute("INSERT OR IGNORE INTO outcomes VALUES (?,?,?)",
                                    (draw[0], now(), canonical(result))).rowcount
        if draws and not validate_history(draws):
            champion.close_finished(db, draws[-1][0])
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
