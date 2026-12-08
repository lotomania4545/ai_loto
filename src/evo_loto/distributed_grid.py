"""Evaluate a bounded research batch in two independent workers."""
import argparse
import json
import math
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from .mathematics import DOMAINS
from .models import Model
from .research import (
    GENERATION_SIZE, PROTOCOL, eligible_history, evaluate_candidate, generation_parents, propose_bayesian,
)
from .search_spaces import candidate, grid_size
from .storage import canonical, connect, digest, history, now, validate_history

BATCH = 16
STRATEGIES = ("grid", "beam", "bayesian", "evolution")


def research_scope(domain, seed, budget, strategy):
    if domain not in (*DOMAINS, "all") or not 0 <= seed < 2**32 or not 1 <= budget <= BATCH:
        raise ValueError("invalid grid domain, seed or budget")
    if strategy not in STRATEGIES:
        raise ValueError("unknown distributed research strategy")
    evolve = strategy == "evolution"
    return canonical([PROTOCOL, seed, domain, evolve, "coverage" if evolve else strategy])


def snapshot(db):
    draws = history(db)
    eligible = eligible_history(db, draws)
    if len(eligible) < 48 or validate_history(eligible):
        raise ValueError("grid research requires 48 continuous eligible draws")
    return digest(draws), eligible[:-16]


def next_cursor(db, version, scope):
    return db.execute("SELECT COALESCE(MAX(cursor)+1,0) FROM trials WHERE version=? AND scope=?",
                      (version, scope)).fetchone()[0]


def plan(db, version, scope, start, domain, seed, budget, strategy):
    boundary = start - start % GENERATION_SIZE
    stop = start + budget
    if strategy != "grid":
        stop = min(stop, boundary + GENERATION_SIZE)
    if strategy in ("grid", "bayesian"):
        stop = min(stop, grid_size(domain))
    if strategy == "bayesian" and start < stop:
        cohort = propose_bayesian(db, version, scope, seed, domain, boundary)
        proposals = cohort[start - boundary:stop - boundary]
        if len(proposals) != stop - start:
            raise ValueError("incomplete Bayesian candidate cohort")
    else:
        parents = (generation_parents(db, version, scope, boundary, beam=strategy == "beam")
                   if strategy in ("beam", "evolution") else ())
        method = "coverage" if strategy == "evolution" else strategy
        proposals = [candidate(method, seed, cursor, domain, parents, "") for cursor in range(start, stop)]
    seen = {identifier for identifier, in db.execute(
        "SELECT model_id FROM trials WHERE version=? AND scope=? AND cursor<? AND metrics IS NOT NULL",
        (version, scope, start))}
    entries = {}
    for cursor, spec in enumerate(proposals, start):
        identifier = spec.hypothesis_id
        entries[cursor] = spec, identifier not in seen
        seen.add(identifier)
    return entries


def monthly_seconds(db, month):
    return db.execute(
        "SELECT COALESCE((SELECT SUM(seconds) FROM trials WHERE month=?),0) + "
        "COALESCE((SELECT SUM(seconds) FROM halving_rungs WHERE month=?),0)",
        (month, month)).fetchone()[0]


def worker(db, shard, *, domain="all", seed=0, budget=BATCH, strategy="grid"):
    scope = research_scope(domain, seed, budget, strategy)
    if monthly_seconds(db, now()[:7]) >= 3600:
        raise ValueError("monthly research budget reached")
    version, draws = snapshot(db)
    start = next_cursor(db, version, scope)
    rows = []
    entries = plan(db, version, scope, start, domain, seed, budget, strategy)
    for cursor, (spec, pending) in list(entries.items())[shard::2]:
        metrics, seconds = evaluate_candidate(spec, draws, seed) if pending else (None, 0.)
        rows.append([cursor, spec.hypothesis_id, metrics, seconds])
    body = {"version": version, "eligible": digest(draws), "scope": scope, "budget": budget,
            "start": start, "shard": shard, "rows": rows}
    return {"body": body, "checksum": digest(body)}


def merge(db, packets, *, domain="all", seed=0, budget=BATCH, strategy="grid"):
    scope = research_scope(domain, seed, budget, strategy)
    if not packets:
        raise ValueError("both grid shards are required")
    db.execute("BEGIN IMMEDIATE")
    with db:
        version, draws = snapshot(db)
        identity = (version, digest(draws), scope, budget)
        accepted = {}
        shards = set()
        start = packets[0]["body"]["start"]
        current = next_cursor(db, version, scope)
        if type(start) is not int or not 0 <= start <= current:
            raise ValueError("invalid starting cursor")
        entries = plan(db, version, scope, start, domain, seed, budget, strategy)
        for packet in packets:
            body = packet["body"]
            shard = body["shard"]
            if (digest(body) != packet["checksum"] or body["start"] != start
                    or (body["version"], body["eligible"], body["scope"], body["budget"]) != identity
                    or type(shard) is not int or shard not in (0, 1) or shard in shards):
                raise ValueError("invalid, duplicate or stale grid packet")
            shards.add(shard)
            if [row[0] for row in body["rows"]] != list(entries)[shard::2]:
                raise ValueError("incomplete grid packet")
            for cursor, identifier, metrics, seconds in body["rows"]:
                spec, pending = entries[cursor]
                valid_metrics = (isinstance(metrics, dict)
                                 and metrics.get("stage") in ("screened_out", "walk_forward")
                                 if pending else metrics is None and seconds == 0)
                if (identifier != spec.hypothesis_id or not math.isfinite(seconds) or seconds < 0
                        or not valid_metrics):
                    raise ValueError("invalid grid evaluation")
                accepted[cursor] = (canonical(Model(spec).serialize()), identifier,
                                    canonical(metrics) if metrics is not None else None, seconds)
        if shards != {0, 1}:
            raise ValueError("both grid shards are required")
        if current != start:
            for cursor, (_, identifier, metrics, _) in accepted.items():
                stored = db.execute(
                    "SELECT model_id,metrics FROM trials WHERE version=? AND scope=? AND cursor=?",
                    (version, scope, cursor)).fetchone()
                if stored != (identifier, metrics):
                    raise ValueError("grid cursor changed before merge")
            return {"inserted": 0, "cursor": current}
        month = now()[:7]
        consumed = monthly_seconds(db, month)
        if consumed + sum(row[-1] for row in accepted.values()) > 3600:
            raise ValueError("monthly research budget reached")
        db.executemany("INSERT INTO trials VALUES (?,?,?,?,?,?,?,?)",
                       ((version, scope, cursor, *row, month) for cursor, row in sorted(accepted.items())))
    return {"inserted": len(accepted), "cursor": start + len(accepted)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("worker").add_argument("shard", type=int, choices=(0, 1))
    commands.add_parser("merge").add_argument("packets", type=Path, nargs=2)
    parser.add_argument("--domain", default=os.getenv("EVO_GRID_DOMAIN", "all"))
    parser.add_argument("--seed", type=int, default=os.getenv("EVO_GRID_SEED", "0"))
    parser.add_argument("--budget", type=int, default=os.getenv("EVO_GRID_BUDGET", str(BATCH)))
    parser.add_argument("--strategy", choices=STRATEGIES, default=os.getenv("EVO_GRID_STRATEGY", "grid"))
    args = parser.parse_args()
    options = {"domain": args.domain, "seed": args.seed, "budget": args.budget, "strategy": args.strategy}
    if args.command == "worker":
        uri = args.db.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            result = worker(db, args.shard, **options)
    else:
        packets = []
        for path in args.packets:
            if path.stat().st_size > 262144:
                parser.error("grid packet exceeds 256 KiB")
            packets.append(json.loads(path.read_text()))
        with closing(connect(args.db)) as db:
            result = merge(db, packets, **options)
    print(canonical(result))


if __name__ == "__main__":
    main()
