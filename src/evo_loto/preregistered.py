"""Register and resolve a chronological comparison on future draws."""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

from .nested_validation import CATALOGS, NESTED_PROTOCOL, NESTED_STRATEGIES, nested_validation
from .research import PROTOCOL, eligible_history
from .storage import canonical, digest, history, now, validate_history

PLAN = "nested-comparison-plan-v1"
RESULT = "nested-comparison-result-v1"
BLOCK = "nested-comparison-block-v1"
JAPAN = ZoneInfo("Asia/Tokyo")


def register(db, first_round, strategy, comparator):
    if strategy == comparator or any(s not in NESTED_STRATEGIES for s in (strategy, comparator)):
        raise ValueError("choose two distinct search strategies")
    db.execute("BEGIN IMMEDIATE")
    with db:
        draws = history(db)
        if not draws or first_round != draws[-1][0] + 1:
            raise ValueError("first round must immediately follow the latest imported draw")
        eligible = eligible_history(db, draws)
        if len(eligible) < 32 or validate_history(eligible):
            raise ValueError("at least 32 continuous eligible prior draws are required")
        existing = db.execute(
            "SELECT payload FROM research_experiments WHERE protocol=? AND "
            "json_extract(payload, '$.end_round') >= ?", (PLAN, first_round)).fetchone()
        if existing:
            raise ValueError("a preregistered comparison already covers this period")
        settings = {"folds": 2, "inner_rounds": 16, "outer_rounds": 8,
                    "candidates": 8, "seed": 0, "domain": "all", "train_window": 20}
        plan = {"first_round": first_round, "end_round": first_round + 15,
                "strategies": [strategy, comparator], "settings": settings,
                "registered_at": now(), "protocols": [NESTED_PROTOCOL, PROTOCOL]}
        identifier = digest(plan)
        db.execute("INSERT INTO research_experiments VALUES (?,?,?,?)",
                   (identifier, plan["registered_at"], PLAN, canonical(plan)))
    return {"id": identifier, **plan}


def resolve(db, identifier):
    row = db.execute("SELECT payload FROM research_experiments WHERE id=? AND protocol=?",
                     (identifier, PLAN)).fetchone()
    if row is None:
        raise ValueError("unknown preregistered comparison")
    plan = json.loads(row[0])
    result_id = digest([RESULT, identifier])
    existing = db.execute("SELECT payload FROM research_experiments WHERE id=?", (result_id,)).fetchone()
    if existing:
        return json.loads(existing[0])
    nested_protocol, research_protocol = plan["protocols"]
    if nested_protocol != NESTED_PROTOCOL or research_protocol not in CATALOGS:
        raise ValueError("the registered evaluation protocols do not match this revision")
    draws = dict(db.execute("SELECT round, day FROM draws"))
    first, end = plan["first_round"], plan["end_round"]
    if not draws or max(draws) < end + 16:
        return {"id": identifier, "status": "pending", "earliest_resolution_round": end + 16}
    registration_day = datetime.fromisoformat(plan["registered_at"]).astimezone(JAPAN).date()
    if first not in draws or draws[first] <= registration_day.isoformat():
        raise ValueError("registration must predate the first draw's Japan calendar day")
    evaluations = [nested_validation(db, strategy=strategy, end_round=end,
                                     research_protocol=research_protocol, **plan["settings"])
                   for strategy in plan["strategies"]]
    if evaluations[0]["data_version"] != evaluations[1]["data_version"]:
        raise ValueError("draw history changed during evaluation. Retry the comparison")
    result = {"id": result_id, "plan_id": identifier, "status": "resolved",
              "first_round": first, "end_round": end, "evaluations": evaluations,
              "mean_difference": evaluations[0]["mean"] - evaluations[1]["mean"]}
    with db:
        db.execute("INSERT OR IGNORE INTO research_experiments VALUES (?,?,?,?)",
                   (result_id, now(), RESULT, canonical(result)))
    return result


def comparisons(db):
    rows = db.execute(
        "SELECT id, payload FROM research_experiments WHERE protocol=? ORDER BY created_at DESC, id",
        (PLAN,))
    for identifier, payload in rows:
        saved = db.execute("SELECT payload FROM research_experiments WHERE id=?",
                           (digest([RESULT, identifier]),)).fetchone()
        block = db.execute("SELECT payload FROM research_experiments WHERE id=?",
                           (digest([BLOCK, identifier]),)).fetchone()
        yield (identifier, json.loads(payload), json.loads(saved[0]) if saved else None,
               json.loads(block[0]) if block else None)


def resolve_ready(db):
    latest = db.execute("SELECT MAX(round) FROM draws").fetchone()[0] or 0
    results = []
    for identifier, plan, saved, _ in comparisons(db):
        if saved or latest < plan["end_round"] + 16:
            continue
        try:
            result = resolve(db, identifier)
        except ValueError as error:
            result = {"plan_id": identifier, "status": "blocked", "reason": str(error)}
            with db:
                db.execute(
                    "INSERT INTO research_experiments VALUES (?,?,?,?) "
                    "ON CONFLICT(id) DO UPDATE SET created_at=excluded.created_at, payload=excluded.payload "
                    "WHERE research_experiments.payload != excluded.payload",
                    (digest([BLOCK, identifier]), now(), BLOCK, canonical(result)))
        results.append(result)
    return results
