"""Deterministic checkpoints, bounded worker batches and research ranking."""
import fcntl
import json
import multiprocessing
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from itertools import repeat
from pathlib import Path

from .adaptive_search import ADAPTIVE_STRATEGIES, cohort
from .ensemble import Ensemble, validate_options
from .evaluation import adjust, validate_train_window, walk_forward
from .halving import ALLOCATIONS, evaluate_rung, full_evaluation, next_rung, save_rung
from .mathematics import DOMAINS
from .models import Hypothesis, Model
from .multiobjective import select as pareto_select
from .bayesian import OBSERVATIONS
from .search_spaces import STRATEGIES, bayesian_cohort, candidate, grid_candidate, space_size
from .storage import canonical, digest, history, now, validate_history

PROTOCOL = "walk-v13"
RANKING_PROTOCOLS = ("walk-v5", "walk-v6", "walk-v7", "walk-v8", "walk-v9", "walk-v10", "walk-v11", "walk-v12", PROTOCOL)
GENERATION_SIZE = 8


def eligible_history(db, draws):
    """Never reuse a consumed holdout as a research feature or target."""
    last_reserved = db.execute("SELECT MAX(end_round) FROM holdouts").fetchone()[0]
    if last_reserved is None:
        return draws
    return [draw for draw in draws if draw[0] > last_reserved]


def evaluate_candidate(spec, draws, seed, retain_screen=False):
    started = time.monotonic()
    model = Model(spec)
    stop = len(draws)
    screen = walk_forward(model, draws, stop - 12, stop, seed, replicates=19, calibration=False)
    metrics = {"stage": "screened_out", "screen": screen}
    if screen["mean"] >= 0.5:
        metrics = full_evaluation(model, draws, seed)
        if retain_screen:
            metrics["screen"] = screen
    return metrics, time.monotonic() - started


def ranking(db, data_version, limit=10):
    rows = db.execute(
        "SELECT t.hypothesis, t.metrics, t.seconds + COALESCE((SELECT SUM(r.seconds) "
        "FROM halving_rungs r WHERE r.version=t.version AND r.scope=t.scope AND r.cursor=t.cursor),0) "
        "FROM trials t WHERE t.version=? AND t.metrics IS NOT NULL "
        "AND json_extract(t.scope, '$[0]') IN (?,?,?,?,?,?,?,?,?) ORDER BY t.scope, t.cursor",
        (data_version, *RANKING_PROTOCOLS))
    distinct: dict[str, tuple] = {}
    for spec, metrics, seconds in rows:
        model = json.loads(spec)
        result = json.loads(metrics)
        identifier = model["hypothesis_id"]
        previous = distinct.get(identifier)
        if previous is None or (previous[1]["stage"] != "walk_forward" and result["stage"] == "walk_forward"):
            distinct[identifier] = (model, result, seconds)
    evaluated = list(distinct.values())
    tested = [entry for entry in evaluated if entry[1]["stage"] == "walk_forward"]
    correction = adjust([m["p_mc_unadjusted"] if m["stage"] == "walk_forward" else 1.
                         for _, m, _ in evaluated])
    for i, (_, result, _) in enumerate(evaluated):
        if result["stage"] == "walk_forward":
            result["descriptive_adjustments"] = {key: values[i] for key, values in correction.items()}
    return sorted(tested, key=lambda item: (-item[1]["fitness"],
                                            item[0]["hypothesis_id"]))[:limit]


def generation_parents(db, version, scope, boundary, beam=False):
    rows = db.execute(
        "SELECT hypothesis FROM trials WHERE version=? AND scope=? AND cursor>=? AND cursor<? "
        "AND json_extract(metrics, '$.stage')='walk_forward' "
        "ORDER BY json_extract(metrics, '$.fitness') DESC, model_id LIMIT 4",
        (version, scope, max(0, boundary - GENERATION_SIZE) if beam else 0, boundary),
    )
    return tuple(Model.deserialize(json.loads(spec)).spec for spec, in rows)


def pareto_parents(db, version, scope, boundary):
    rows = db.execute(
        "SELECT hypothesis,metrics,seconds FROM trials WHERE version=? AND scope=? AND cursor<? "
        "AND json_extract(metrics, '$.stage')='walk_forward' ORDER BY cursor DESC LIMIT 64",
        (version, scope, boundary),
    )
    entries = [(json.loads(spec), json.loads(metrics), seconds) for spec, metrics, seconds in rows]
    return tuple(Model.deserialize(spec).spec for spec, _, _ in pareto_select(entries, 4))


def propose_bayesian(db, version, scope, seed, domain, boundary):
    seen = {identifier for identifier, in db.execute(
        "SELECT model_id FROM trials WHERE version=? AND scope=? AND cursor<?",
        (version, scope, boundary),
    )}
    observations = [(Model.deserialize(json.loads(spec)).spec, score) for spec, score in db.execute(
        "SELECT hypothesis,json_extract(metrics,'$.fitness') FROM trials "
        "WHERE version=? AND scope=? AND cursor<? AND json_extract(metrics,'$.stage')='walk_forward' "
        "ORDER BY cursor DESC LIMIT ?", (version, scope, boundary, OBSERVATIONS),
    )]
    return bayesian_cohort(seed, boundary, domain, seen, observations, now())


def propose_adaptive(db, version, scope, strategy, seed, domain, boundary):
    existing = db.execute(
        "SELECT payload FROM optimizer_cohorts WHERE version=? AND scope=? AND boundary=?",
        (version, scope, boundary),
    ).fetchone()
    if existing:
        plan = json.loads(existing[0])
    else:
        earlier = [json.loads(payload) for payload, in db.execute(
            "SELECT payload FROM optimizer_cohorts WHERE version=? AND scope=? AND boundary<? "
            "ORDER BY boundary", (version, scope, boundary),
        )]
        scores = [json.loads(payload)["screen"]["mean"] for payload, in db.execute(
            "SELECT metrics FROM trials WHERE version=? AND scope=? AND cursor>=? AND cursor<? "
            "ORDER BY cursor", (version, scope, boundary - GENERATION_SIZE, boundary),
        )]
        seen = {index for entry in earlier for index in entry["proposals"]}
        previous = earlier[-1] if earlier else None
        plan = cohort(strategy, seed, boundary, GENERATION_SIZE, domain, previous, scores, seen)
        with db:
            db.execute("INSERT INTO optimizer_cohorts VALUES (?,?,?,?)",
                       (version, scope, boundary, canonical(plan)))
            if strategy == "mcts" and previous:
                # Older proposals are needed for deduplication; the cumulative tree is not.
                db.execute("UPDATE optimizer_cohorts SET payload=? "
                           "WHERE version=? AND scope=? AND boundary=?",
                           (canonical({"proposals": previous["proposals"]}), version, scope,
                            boundary - GENERATION_SIZE))
    created_at = now()
    return [grid_candidate(seed, index, domain, created_at) for index in plan["proposals"]]


def stop_worker_when_parent_exits():
    parent = multiprocessing.parent_process()
    if parent is not None:
        def watch():
            parent.join()
            os._exit(1)

        threading.Thread(target=watch, daemon=True).start()


def run(db, seed=0, domain="all", budget=24, minutes=5, workers=1, evolve=False,
        monthly_minutes=60, storage_mb=64, stop_requested=None, strategy="coverage", allocation="fixed"):
    path = db.execute("PRAGMA database_list").fetchone()[2]
    arguments = (db, seed, domain, budget, minutes, workers, evolve, monthly_minutes, storage_mb,
                 stop_requested, strategy, allocation)
    if not path:
        return _run(*arguments)
    with Path(path + ".research.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("research is already running on this SQLite database") from exc
        return _run(*arguments)


def _run(db, seed=0, domain="all", budget=24, minutes=5, workers=1, evolve=False,
        monthly_minutes=60, storage_mb=64, stop_requested=None, strategy="coverage", allocation="fixed"):
    if (domain not in (*DOMAINS, "all") or not 1 <= budget <= 500
            or not 1 <= minutes <= 20 or not 1 <= workers <= 4
            or not 0 <= seed < 2**32 or not 1 <= monthly_minutes <= 600
            or not 1 <= storage_mb <= 128):
        raise ValueError("invalid domain, seed or research budget")
    if strategy not in STRATEGIES or (evolve and strategy != "coverage"):
        raise ValueError("choose a supported strategy; evolve uses coverage")
    if allocation not in ALLOCATIONS:
        raise ValueError("unknown evaluation allocation")
    all_draws = history(db)
    eligible = eligible_history(db, all_draws)
    if len(eligible) < 48 or validate_history(eligible):
        raise ValueError("research requires at least 48 continuous draws after the last used holdout")
    # The newest draws are excluded from selection. Only separately committed
    # forecasts provide independent evidence for this adaptive procedure.
    draws = eligible[:-16]
    data_version = digest(all_draws)
    parts = [PROTOCOL, seed, domain, evolve, strategy]
    if allocation != "fixed":
        parts.append(allocation)
    scope = canonical(parts)
    row = db.execute("SELECT MAX(cursor) FROM trials WHERE version=? AND scope=?",
                     (data_version, scope)).fetchone()
    cursor = 0 if row[0] is None else row[0] + 1
    theoretical = space_size(strategy, domain)
    deadline = time.monotonic() + 60 * minutes
    processed = 0
    reason = "candidate_budget"
    proposal_boundary = -1
    proposals: list[Hypothesis] = []
    # Spawn workers so they cannot inherit the SQLite connection or the database lock.
    pool = (ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                initializer=stop_worker_when_parent_exits)
            if workers > 1 else None)
    try:
        while allocation == "halving" or processed < budget:
            if stop_requested and stop_requested():
                reason = "interrupted"
                break
            month = now()[:7]
            consumed = db.execute(
                "SELECT COALESCE((SELECT SUM(seconds) FROM trials WHERE month=?),0) + "
                "COALESCE((SELECT SUM(seconds) FROM halving_rungs WHERE month=?),0)",
                (month, month)).fetchone()[0]
            pages = db.execute("PRAGMA page_count").fetchone()[0]
            page_size = db.execute("PRAGMA page_size").fetchone()[0]
            if (time.monotonic() >= deadline or consumed >= monthly_minutes * 60
                    or pages * page_size >= storage_mb * 1024**2):
                reason = "resource_budget"
                break
            if allocation == "halving" and cursor and (cursor % GENERATION_SIZE == 0 or cursor == theoretical):
                cohort_start = (cursor - 1) // GENERATION_SIZE * GENERATION_SIZE
                rung, work = next_rung(db, data_version, scope, cohort_start, cursor)
                if work:
                    entries = work[:workers]
                    specs = [entry.hypothesis for entry in entries]
                    results = (pool.map(evaluate_rung, specs, repeat(draws), repeat(seed), repeat(rung))
                               if pool else (evaluate_rung(spec, draws, seed, rung) for spec in specs))
                    save_rung(db, data_version, scope, rung, entries, list(results), month)
                    continue
            if processed >= budget:
                break
            boundary = cursor - cursor % GENERATION_SIZE
            batch = min(workers, budget - processed, boundary + GENERATION_SIZE - cursor)
            if theoretical is not None:
                if cursor >= theoretical:
                    reason = "space_exhausted"
                    break
                batch = min(batch, theoretical - cursor)
            parents = (generation_parents(db, data_version, scope, boundary, beam=strategy == "beam")
                       if evolve or strategy == "beam" else ())
            if strategy == "pareto":
                parents = pareto_parents(db, data_version, scope, boundary)
            if strategy == "bayesian" or strategy in ADAPTIVE_STRATEGIES:
                if proposal_boundary != boundary:
                    if strategy == "bayesian":
                        proposals = propose_bayesian(db, data_version, scope, seed, domain, boundary)
                    else:
                        proposals = propose_adaptive(db, data_version, scope, strategy, seed, domain, boundary)
                    proposal_boundary = boundary
                candidates = proposals[cursor - boundary:cursor - boundary + batch]
            else:
                candidates = [candidate(strategy, seed, cursor + offset, domain, parents, now())
                              for offset in range(batch)]
            pending: dict[str, Hypothesis] = {}
            for spec in candidates:
                identifier = spec.hypothesis_id
                prior = db.execute(
                    "SELECT 1 FROM trials WHERE version=? AND scope=? AND model_id=? "
                    "AND metrics IS NOT NULL",
                    (data_version, scope, identifier)).fetchone()
                if not prior:
                    pending.setdefault(identifier, spec)
            if allocation == "halving":
                results = (pool.map(evaluate_rung, pending.values(), repeat(draws), repeat(seed), repeat(0))
                           if pool else (evaluate_rung(spec, draws, seed, 0) for spec in pending.values()))
            else:
                retain_screen = strategy in ADAPTIVE_STRATEGIES
                results = (pool.map(evaluate_candidate, pending.values(), repeat(draws),
                                    repeat(seed), repeat(retain_screen))
                           if pool else (evaluate_candidate(spec, draws, seed, retain_screen)
                                         for spec in pending.values()))
            evaluated = dict(zip(pending, results, strict=True))
            with db:
                for offset, spec in enumerate(candidates):
                    metrics, seconds = evaluated.pop(spec.hypothesis_id, (None, 0.))
                    db.execute("INSERT INTO trials VALUES (?,?,?,?,?,?,?,?)",
                               (data_version, scope, cursor + offset, canonical(Model(spec).serialize()),
                                spec.hypothesis_id, canonical(metrics) if metrics else None,
                                seconds, month))
            cursor += batch
            processed += batch
    except BrokenProcessPool:
        if not stop_requested or not stop_requested():
            raise
        reason = "interrupted"
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    if theoretical == cursor and reason == "candidate_budget":
        reason = "space_exhausted"
    return {"version": data_version, "cursor": cursor, "processed": processed, "stop": reason,
            "strategy": strategy, "allocation": allocation, "theoretical_candidates": theoretical}


def status(db):
    generated, unique, tested, seconds = db.execute(
        "SELECT COUNT(*), COUNT(DISTINCT model_id), COUNT(metrics), COALESCE(SUM(seconds),0) "
        "FROM trials").fetchone()
    domains = dict.fromkeys(DOMAINS, 0)
    full = 0
    for payload, metrics in db.execute("SELECT hypothesis, metrics FROM trials WHERE metrics IS NOT NULL"):
        domains[json.loads(payload)["mathematical_domain"]] += 1
        full += json.loads(metrics)["stage"] == "walk_forward"
    strategies = {strategy: {"generated": count, "evaluated": measured}
                  for strategy, count, measured in db.execute(
                      "SELECT COALESCE(json_extract(scope, '$[4]'), 'coverage'), "
                      "COUNT(*), COUNT(metrics) FROM trials GROUP BY 1")}
    rung_counts = dict(db.execute("SELECT rung,COUNT(*) FROM halving_rungs GROUP BY rung"))
    halving_seconds = db.execute("SELECT COALESCE(SUM(seconds),0) FROM halving_rungs").fetchone()[0]
    return {"generated": generated, "unique": unique, "evaluated": tested, "walk_forward": full,
            "halving_rungs": rung_counts,
            "strategies": strategies,
            "worker_seconds": seconds + halving_seconds, "domains": domains}


def evaluate_holdout(db, seed=0, ensemble_members=0, ensemble_mode="rank", ticket_policy="rank",
                     train_window=None):
    """Evaluate a model selected before the reserved range, once."""
    validate_options(ensemble_members, ensemble_mode, ticket_policy)
    validate_train_window(train_window)
    with db:
        db.execute("BEGIN IMMEDIATE")
        draws = history(db)
        if len(draws) < 48 or validate_history(draws):
            raise ValueError("holdout requires continuous chronological data")
        boundary = len(draws) - 16
        start, end = draws[boundary][0], draws[-1][0]
        prior = db.execute("SELECT 1 FROM holdouts WHERE start_round<=? AND end_round>=?",
                           (end, start)).fetchone()
        if prior:
            raise ValueError("holdout overlaps a previously evaluated range")
        for payload, in db.execute("SELECT metrics FROM trials WHERE metrics IS NOT NULL"):
            metrics = json.loads(payload)
            evaluation = metrics if metrics["stage"] == "walk_forward" else metrics["screen"]
            if evaluation["start_round"] <= end and evaluation["end_round"] >= start:
                raise ValueError("holdout overlaps an earlier research range")
        data_version = digest(draws)
        tested = ranking(db, data_version, ensemble_members or 1)
        if not tested:
            raise ValueError("no model selected for this dataset")
        if len(tested) < ensemble_members:
            raise ValueError("not enough evaluated models for the requested ensemble")
        spec = tested[0][0]
        eligible = eligible_history(db, draws)
        if len(eligible) < 48:
            raise ValueError("holdout requires 48 draws after the last used holdout")
        start_index = len(eligible) - 16
        members = [entry[0] for entry in tested]
        model = Ensemble(members, ensemble_mode, ticket_policy) if ensemble_members else Model.deserialize(spec)
        metrics = walk_forward(model, eligible, start_index, len(eligible), seed, train_window=train_window)
        if ensemble_members:
            if ensemble_mode != "rank" or ticket_policy != "rank":
                metrics["rank_ensemble"] = walk_forward(
                    Ensemble(members), eligible, start_index, len(eligible), seed, train_window=train_window)
            if ticket_policy != "rank" and ensemble_mode != "rank":
                metrics["same_mode_rank_tickets"] = walk_forward(
                    Ensemble(members, ensemble_mode), eligible, start_index, len(eligible), seed,
                    train_window=train_window)
            if ticket_policy in ("triple", "shape"):
                metrics["same_mode_pair_tickets"] = walk_forward(
                    Ensemble(members, ensemble_mode, "pair"), eligible, start_index, len(eligible), seed,
                    train_window=train_window)
                other = "shape" if ticket_policy == "triple" else "triple"
                metrics[f"same_mode_{other}_tickets"] = walk_forward(
                    Ensemble(members, ensemble_mode, other), eligible, start_index, len(eligible), seed,
                    train_window=train_window)
            baseline = walk_forward(Model.deserialize(spec), eligible, start_index, len(eligible), seed,
                                    train_window=train_window)
            metrics["ensemble_definition"] = model.serialize()
            metrics["single_model"] = {"hypothesis_id": spec["hypothesis_id"], "metrics": baseline}
            metrics["selection_end_round"] = max(entry[1]["end_round"] for entry in tested)
        identifier = model.serialize()["hypothesis_id"]
        db.execute("INSERT INTO holdouts VALUES (?,?,?,?,?,?)",
                   (start, end, now(), identifier, data_version, canonical(metrics)))
    return {"hypothesis_id": identifier, "data_version": data_version, "holdout": metrics}
