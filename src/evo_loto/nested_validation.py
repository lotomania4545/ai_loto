"""Bounded nested chronological validation with a new selection in each fold."""
import json
from statistics import mean

from .evaluation import validate_train_window, walk_forward
from .mathematics import DOMAINS
from .models import Model
from .research import PROTOCOL, eligible_history
from .search_spaces import candidate, space_size
from .storage import canonical, digest, history, now, validate_history

NESTED_PROTOCOL = "nested-walk-forward-v1"
NESTED_STRATEGIES = ("coverage", "grid", "random")


def nested_validation(db, *, seed=0, domain="all", strategy="grid", candidates=8, folds=4,
                      inner_rounds=16, outer_rounds=8, train_window=None):
    validate_train_window(train_window)
    if (not 0 <= seed < 2**32 or domain not in (*DOMAINS, "all") or strategy not in NESTED_STRATEGIES
            or not 2 <= candidates <= 24 or not 2 <= folds <= 8
            or not 8 <= inner_rounds <= 64 or not 4 <= outer_rounds <= 32):
        raise ValueError("invalid nested validation parameters")
    theoretical = space_size(strategy, domain)
    if theoretical is not None and candidates > theoretical:
        raise ValueError("candidate budget exceeds the search space")
    # Keep the final reserve out of both the outer and inner loops.
    eligible = eligible_history(db, history(db))
    draws = eligible[:-16]
    boundary = len(draws) - folds * outer_rounds
    if boundary - inner_rounds < 16 or validate_history(eligible):
        raise ValueError("insufficient continuous history for the nested folds")
    data_version = digest(draws)
    settings = {"seed": seed, "domain": domain, "strategy": strategy, "candidates": candidates,
                "folds": folds, "inner_rounds": inner_rounds, "outer_rounds": outer_rounds,
                "train_window": train_window}
    identifier = digest([NESTED_PROTOCOL, PROTOCOL, data_version, settings])
    cached = db.execute("SELECT payload FROM research_experiments WHERE id=?", (identifier,)).fetchone()
    if cached:
        return json.loads(cached[0])

    # The candidate pool is defined without access to any of the outcomes.
    specs = [candidate(strategy, seed, index, domain, (), "") for index in range(candidates)]
    splits = []
    for fold in range(folds):
        start = boundary + fold * outer_rounds
        stop = start + outer_rounds
        inner_start = start - inner_rounds
        available = draws[:start]
        measured = [
            (spec, walk_forward(Model(spec), available, inner_start, start, seed + fold,
                                replicates=19, calibration=False, train_window=train_window))
            for spec in specs
        ]
        winner, selection = min(measured, key=lambda item: (-item[1]["mean"], item[0].hypothesis_id))
        metrics = walk_forward(Model(winner), draws[:stop], start, stop, seed + fold,
                               train_window=train_window)
        splits.append({"fold": fold + 1, "selection_start_round": selection["start_round"],
                       "selection_end_round": selection["end_round"],
                       "selection_mean": selection["mean"], "hypothesis_id": winner.hypothesis_id,
                       "outer": metrics})

    result = {"id": identifier, "protocol": NESTED_PROTOCOL, "research_protocol": PROTOCOL,
              "data_version": data_version, "settings": settings, "splits": splits,
              "outer_draws": folds * outer_rounds,
              "mean": mean(split["outer"]["mean"] for split in splits),
              "baseline_mean": mean(split["outer"]["baseline_mean"] for split in splits),
              "null_mean": splits[0]["outer"]["null_mean"]}
    with db:
        db.execute("INSERT OR IGNORE INTO research_experiments VALUES (?,?,?,?)",
                   (identifier, now(), NESTED_PROTOCOL, canonical(result)))
    return result
