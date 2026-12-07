"""Re-run bounded adaptive searches on independently generated fair histories."""
import json
from contextlib import closing
from random import Random

from .halving import ALLOCATIONS
from .research import GENERATION_SIZE, PROTOCOL, eligible_history, ranking, run
from .search_spaces import STRATEGIES
from .storage import canonical, connect, digest, history, now, validate_history

CONTROL_PROTOCOL = "search-replay-v1"


def simulate(draws, rng):
    result: list[tuple] = []
    for number, day, _, _, _ in draws:
        *main, bonus = rng.sample(range(1, 44), 7)
        result.append((number, day, tuple(sorted(main)), bonus, {}))
    return result


def replay(draws, budget, seed, evolve, strategy, allocation):
    with closing(connect(":memory:")) as isolated:
        isolated.executemany(
            "INSERT INTO draws VALUES (?,?,?,?,?,?,?,?)",
            ((number, day, canonical(main), bonus, canonical(prizes), "replay", "", "")
             for number, day, main, bonus, prizes in draws),
        )
        isolated.commit()
        result = run(isolated, seed=seed, budget=budget, evolve=evolve, strategy=strategy, allocation=allocation)
        if result["processed"] != budget or result["stop"] not in ("candidate_budget", "space_exhausted"):
            raise ValueError("replay exceeded the resource budget")
        ranked = ranking(isolated, result["version"], 1)
        return ranked[0][1]["fitness"] if ranked else None


def negative_control(db, budget=12, replicates=19, seed=0, evolve=False, strategy="coverage", allocation="fixed"):
    if not 1 <= budget <= 24 or not 1 <= replicates <= 39 or not 0 <= seed < 2**32:
        raise ValueError("negative control limit: 24 candidates, 39 replicates and a uint32 seed")
    if strategy not in STRATEGIES or (evolve and strategy != "coverage"):
        raise ValueError("choose a supported strategy; evolve uses coverage")
    if allocation not in ALLOCATIONS or (allocation == "halving" and budget % GENERATION_SIZE):
        raise ValueError("halving negative controls require a multiple of eight candidates")
    draws = eligible_history(db, history(db))[-128:]
    if len(draws) < 48 or validate_history(draws):
        raise ValueError("negative control requires 48 continuous draws")
    version = digest(draws)
    identifier = digest([CONTROL_PROTOCOL, PROTOCOL, version, budget, replicates, seed, evolve, strategy])
    if allocation != "fixed":
        identifier = digest([identifier, allocation])
    existing = db.execute("SELECT payload FROM research_experiments WHERE id=?", (identifier,)).fetchone()
    if existing:
        return json.loads(existing[0])
    observed = replay(draws, budget, seed, evolve, strategy, allocation)
    rng = Random(f"fair-draw:{seed}")
    simulated = [replay(simulate(draws, rng), budget, seed, evolve, strategy, allocation) for _ in range(replicates)]
    exceedances = (replicates if observed is None else
                   sum(score is not None and score >= observed for score in simulated))
    result = {"id": identifier, "protocol": CONTROL_PROTOCOL, "research_protocol": PROTOCOL,
              "data_version": version, "start_round": draws[0][0], "end_round": draws[-1][0],
              "seed": seed, "evolution": evolve, "strategy": strategy, "allocation": allocation,
              "candidates_per_search": budget,
              "simulated_searches": replicates, "observed_max_fitness": observed,
              "null_max_fitness": simulated, "p_mc": (1 + exceedances) / (1 + replicates)}
    with db:
        db.execute("INSERT OR IGNORE INTO research_experiments VALUES (?,?,?,?)",
                   (identifier, now(), CONTROL_PROTOCOL, canonical(result)))
    return result
