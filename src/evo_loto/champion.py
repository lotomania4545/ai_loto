"""Fixed prospective cohorts with a cumulative error budget."""
import json
from math import log
from statistics import mean

from .storage import canonical, now

COHORT_ROUNDS = 64
MIN_FORECASTS = 48
FAMILY_ALPHA = 0.05


def current(db):
    for candidate, decision in db.execute(
        "SELECT candidate, decision FROM competitions WHERE decision IS NOT NULL ORDER BY id DESC"
    ):
        if json.loads(decision)["promoted"]:
            return json.loads(candidate)
    return None


def active(db, target, ranked, dry_run):
    row = db.execute(
        "SELECT id, candidate, incumbent FROM competitions WHERE decision IS NULL "
        "AND start_round<=? AND end_round>=?", (target, target)).fetchone()
    if row:
        return row[0], json.loads(row[1]), json.loads(row[2]) if row[2] else None
    if dry_run or db.execute("SELECT 1 FROM competitions WHERE decision IS NULL").fetchone():
        return None
    fought = {json.loads(payload)["hypothesis_id"]
              for payload, in db.execute("SELECT candidate FROM competitions")}
    candidate = next((spec for spec, _, _ in ranked if spec["hypothesis_id"] not in fought), None)
    if candidate is None:
        return None
    incumbent = current(db)
    insert = db.execute("INSERT INTO competitions(start_round,end_round,registered_at,candidate,incumbent) "
                        "VALUES (?,?,?,?,?)", (target, target + COHORT_ROUNDS - 1, now(),
                                              canonical(candidate), canonical(incumbent) if incumbent else None))
    return insert.lastrowid, candidate, incumbent


def compare(differences):
    wins = sum(value > 0 for value in differences)
    losses = sum(value < 0 for value in differences)
    # Under a fair uniform draw, the first ticket can be swapped with the
    # comparator, even when the tickets overlap or depend on past draws.
    return {"wins": wins, "losses": losses, "mean_delta": mean(differences) if differences else 0.,
            "log_e": wins * log(1.5) + losses * log(0.5)}


def decide(competition_id, results, has_incumbent):
    alpha = FAMILY_ALPHA / (competition_id * (competition_id + 1))
    controls = ["baseline", "incumbent"] if has_incumbent else ["baseline"]
    comparisons = {control: compare([result["candidate"] - result[control] for result in results])
                   for control in controls}
    enough = len(results) >= MIN_FORECASTS
    promoted = enough and all(item["mean_delta"] > 0 and item["log_e"] >= -log(alpha)
                              for item in comparisons.values())
    return {"protocol": "first-ticket-e-v1", "promoted": promoted, "alpha": alpha,
            "comparisons": comparisons, "forecasts": len(results),
            "status": "promoted" if promoted else "not_promoted" if enough else "insufficient"}


def close_finished(db, latest_round):
    rows = db.execute("SELECT id,start_round,end_round,incumbent FROM competitions "
                      "WHERE decision IS NULL AND end_round<=?", (latest_round,)).fetchall()
    for identifier, start, end, incumbent in rows:
        results = []
        for payload, in db.execute("SELECT payload FROM outcomes WHERE round BETWEEN ? AND ? "
                                  "ORDER BY round", (start, end)):
            result = json.loads(payload).get("competition")
            if result and result["id"] == identifier:
                results.append(result)
        decision = decide(identifier, results, bool(incumbent))
        db.execute("UPDATE competitions SET decision=?,decided_at=? WHERE id=?",
                   (canonical(decision), now(), identifier))


def status(db):
    promoted = current(db)
    competitions = []
    for identifier, start, end, candidate, incumbent, decision in db.execute(
        "SELECT id,start_round,end_round,candidate,incumbent,decision FROM competitions ORDER BY id DESC"
    ):
        competitions.append({"id": identifier, "start_round": start, "end_round": end,
                             "challenger": json.loads(candidate)["hypothesis_id"],
                             "incumbent": json.loads(incumbent)["hypothesis_id"] if incumbent else None,
                             "decision": json.loads(decision) if decision else None})
    return {"champion": promoted["hypothesis_id"] if promoted else None, "competitions": competitions}
