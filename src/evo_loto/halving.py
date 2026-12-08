"""Persisted successive halving for fixed groups of candidates."""
import json
import time
from dataclasses import dataclass

from .evaluation import walk_forward
from .models import Hypothesis, Model
from .storage import canonical

ALLOCATIONS = ("fixed", "halving")


def full_evaluation(model, draws, seed):
    stop = len(draws)
    metrics = {"stage": "walk_forward", **walk_forward(model, draws, max(16, stop - 64), stop, seed)}
    metrics["fitness"] = (metrics["excess"] - 0.25 * metrics["stability"]
                          + 0.2 * metrics["rates"]["5"] - 0.005 * model.get_complexity())
    return metrics


def evaluate_rung(spec, draws, seed, rung):
    started = time.monotonic()
    model = Model(spec)
    if rung == 2:
        metrics = full_evaluation(model, draws, seed)
    else:
        stop = len(draws)
        window = (8, 12)[rung]
        # Early stages rank on inexpensive scores and do not use probability calibration.
        metrics = walk_forward(model, draws, stop - window, stop, seed,
                               replicates=19, calibration=False)
        if rung == 0:
            metrics = {"stage": "halving_pending", "screen": metrics}
    return metrics, time.monotonic() - started


@dataclass(frozen=True)
class CandidateResult:
    cursor: int
    identifier: str
    hypothesis: Hypothesis
    metrics: dict


def top_half(candidates, score):
    return sorted(candidates, key=lambda entry: (-score(entry), entry.identifier))[
        : (len(candidates) + 1) // 2]


def next_rung(db, version, scope, start, end):
    """Plan a completed cohort's next rung from saved scores."""
    rows = db.execute(
        "SELECT cursor,model_id,hypothesis,metrics FROM trials "
        "WHERE version=? AND scope=? AND cursor>=? AND cursor<? AND metrics IS NOT NULL",
        (version, scope, start, end),
    ).fetchall()
    unfinished = [cursor for cursor, _, _, metrics in rows
                  if json.loads(metrics)["stage"] == "halving_pending"]
    if not unfinished:
        return None, []
    candidates = [CandidateResult(cursor, identifier, Model.deserialize(json.loads(spec)).spec,
                                  json.loads(metrics))
                  for cursor, identifier, spec, metrics in rows]
    scores = {(cursor, rung): json.loads(metrics) for cursor, rung, metrics in db.execute(
        "SELECT cursor,rung,metrics FROM halving_rungs "
        "WHERE version=? AND scope=? AND cursor>=? AND cursor<?",
        (version, scope, start, end),
    )}

    # Both finalist and pruned rows retain their stage-0 scores.
    survivors = top_half(candidates, lambda entry: entry.metrics["screen"]["mean"])
    pending = [entry for entry in survivors if (entry.cursor, 1) not in scores]
    if pending:
        return 1, pending
    finalists = top_half(survivors, lambda entry: scores[entry.cursor, 1]["mean"])
    pending = [entry for entry in finalists if (entry.cursor, 2) not in scores]
    if pending:
        return 2, pending
    with db:
        for entry in candidates:
            if entry.metrics["stage"] == "halving_pending":
                db.execute("UPDATE trials SET metrics=? WHERE version=? AND scope=? AND cursor=?",
                           (canonical({**entry.metrics, "stage": "halving_pruned"}),
                            version, scope, entry.cursor))
    return None, []


def save_rung(db, version, scope, rung, entries, results, month):
    with db:
        for entry, (metrics, seconds) in zip(entries, results, strict=True):
            db.execute("INSERT INTO halving_rungs VALUES (?,?,?,?,?,?,?)",
                       (version, scope, entry.cursor, rung, canonical(metrics), seconds, month))
            if rung == 2:
                db.execute("UPDATE trials SET metrics=? WHERE version=? AND scope=? AND cursor=?",
                           (canonical({**metrics, "screen": entry.metrics["screen"]}),
                            version, scope, entry.cursor))
