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


WALK_V5_DOMAINS = ("frequency", "recency", "gap", "trend", "number_theory", "sequence", "lattice",
                   "geometry", "multidimensional", "graph", "signal", "nonlinear", "transition",
                   "hypergraph", "autocorrelation", "entropy", "toroidal", "triangle")
WALK_V6_DOMAINS = (*WALK_V5_DOMAINS, "gap_survival", "haar_detail")
WALK_V7_DOMAINS = (*WALK_V6_DOMAINS, "pagerank")
WALK_V8_DOMAINS = (*WALK_V7_DOMAINS, "markov_transition")
WALK_V9_DOMAINS = (*WALK_V8_DOMAINS, "dct_smooth")
WALK_V10_DOMAINS = (*WALK_V9_DOMAINS, "change_point")
WALK_V11_DOMAINS = (*WALK_V10_DOMAINS, "autoregression")
CATALOGS = {"walk-v5": WALK_V5_DOMAINS,
            "walk-v6": WALK_V6_DOMAINS,
            "walk-v7": WALK_V7_DOMAINS,
            "walk-v8": WALK_V8_DOMAINS,
            "walk-v9": WALK_V9_DOMAINS,
            "walk-v10": WALK_V10_DOMAINS,
            "walk-v11": WALK_V11_DOMAINS,
            "walk-v12": (*WALK_V11_DOMAINS, "local_level"),
            PROTOCOL: DOMAINS}


def prepare_nested(db, *, seed=0, domain="all", strategy="grid", candidates=8, folds=4,
                      inner_rounds=16, outer_rounds=8, train_window=None, end_round=None, research_protocol=PROTOCOL):
    catalog = CATALOGS.get(research_protocol)
    if catalog is None:
        raise ValueError("unsupported nested research protocol")
    validate_train_window(train_window)
    if (not 0 <= seed < 2**32 or domain not in (*catalog, "all") or strategy not in NESTED_STRATEGIES
            or not 2 <= candidates <= 24 or not 2 <= folds <= 8
            or not 8 <= inner_rounds <= 64 or not 4 <= outer_rounds <= 32):
        raise ValueError("invalid nested validation parameters")
    theoretical = space_size(strategy, domain, catalog)
    if theoretical is not None and candidates > theoretical:
        raise ValueError("candidate budget exceeds the search space")
    # Keep the final reserve out of both the outer and inner loops.
    eligible = eligible_history(db, history(db))
    draws = eligible[:-16]
    if end_round is not None:
        if type(end_round) is not int or not draws or not draws[0][0] <= end_round <= draws[-1][0]:
            raise ValueError("end round must be within eligible history before the final reserve")
        draws = [draw for draw in draws if draw[0] <= end_round]
        if draws[-1][0] != end_round:
            raise ValueError("end round is missing from eligible history")
    boundary = len(draws) - folds * outer_rounds
    if boundary - inner_rounds < 16 or validate_history(eligible):
        raise ValueError("insufficient continuous history for the nested folds")
    data_version = digest(draws)
    settings = {"seed": seed, "domain": domain, "strategy": strategy, "candidates": candidates,
                "folds": folds, "inner_rounds": inner_rounds, "outer_rounds": outer_rounds,
                "train_window": train_window}
    if end_round is not None:
        settings["end_round"] = end_round
    identifier = digest([NESTED_PROTOCOL, research_protocol, data_version, settings])
    return draws, settings, identifier, data_version


def evaluate_fold(draws, settings, fold, *, research_protocol=PROTOCOL):
    folds = settings["folds"]
    if type(fold) is not int or not 0 <= fold < folds:
        raise ValueError("invalid fold index")
    seed = settings["seed"]
    outer_rounds = settings["outer_rounds"]
    inner_rounds = settings["inner_rounds"]
    train_window = settings["train_window"]
    boundary = len(draws) - folds * outer_rounds
    specs = [candidate(settings["strategy"], seed, index, settings["domain"], (), "",
                       catalog=CATALOGS[research_protocol])
             for index in range(settings["candidates"])]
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
    return {"fold": fold + 1, "selection_start_round": selection["start_round"],
            "selection_end_round": selection["end_round"],
            "selection_mean": selection["mean"], "hypothesis_id": winner.hypothesis_id,
            "outer": metrics}


def save_nested(db, settings, identifier, data_version, splits, *, research_protocol=PROTOCOL):
    folds = settings["folds"]
    outer_rounds = settings["outer_rounds"]
    result = {"id": identifier, "protocol": NESTED_PROTOCOL, "research_protocol": research_protocol,
              "data_version": data_version, "settings": settings, "splits": splits,
              "outer_draws": folds * outer_rounds,
              "mean": mean(split["outer"]["mean"] for split in splits),
              "baseline_mean": mean(split["outer"]["baseline_mean"] for split in splits),
              "null_mean": splits[0]["outer"]["null_mean"]}
    with db:
        db.execute("INSERT OR IGNORE INTO research_experiments VALUES (?,?,?,?)",
                   (identifier, now(), NESTED_PROTOCOL, canonical(result)))
    return result



def nested_validation(db, *, research_protocol=PROTOCOL, **options):
    draws, settings, identifier, data_version = prepare_nested(db, research_protocol=research_protocol, **options)
    cached = db.execute("SELECT payload FROM research_experiments WHERE id=?", (identifier,)).fetchone()
    if cached:
        return json.loads(cached[0])
    splits = [evaluate_fold(draws, settings, fold, research_protocol=research_protocol)
              for fold in range(settings["folds"])]
    return save_nested(db, settings, identifier, data_version, splits, research_protocol=research_protocol)
