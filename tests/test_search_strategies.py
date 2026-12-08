import json
from contextlib import closing
from datetime import date
from math import isfinite

import pytest

from src.evo_loto.experiments import negative_control
from src.evo_loto.mathematics import features
from src.evo_loto.research import run
from src.evo_loto.search_spaces import SPATIAL, candidate, grid_size
from src.evo_loto.storage import connect
from tests.test_prospective_research import load_draws
from tests.test_research_resume import evaluated_rows


def test_grid_has_exact_size_and_covers_every_spatial_width():
    size = grid_size("lattice")
    hypotheses = [candidate("grid", 5, cursor, "lattice", (), "") for cursor in range(size)]
    assert len({model.hypothesis_id for model in hypotheses}) == size
    assert {model.width for model in hypotheses} == set(range(2, 23))
    seen = {candidate("grid", 0, cursor, "all", (), "").mathematical_domain
            for cursor in range(18)}
    assert set(SPATIAL) <= seen
    with pytest.raises(ValueError):
        candidate("grid", 5, size, "lattice", (), "")


def test_grid_exhaustion_and_separate_scope():
    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1))
        size = grid_size("transition")
        result = run(db, seed=1, budget=size + 1, domain="transition", strategy="grid")
        assert result["processed"] == result["theoretical_candidates"] == size
        assert result["stop"] == "space_exhausted"
        assert run(db, seed=1, domain="transition", strategy="grid")["processed"] == 0
        assert run(db, seed=1, budget=1, domain="transition", strategy="random")["cursor"] == 1


@pytest.mark.parametrize("strategy", ["beam", "random"])
def test_new_strategies_resume_deterministically(strategy):
    with closing(connect(":memory:")) as whole, closing(connect(":memory:")) as split:
        for db in (whole, split):
            load_draws(db, date(2026, 1, 1))
        run(whole, seed=7, budget=12, workers=2, strategy=strategy)
        run(split, seed=7, budget=10, strategy=strategy)
        run(split, seed=7, budget=2, strategy=strategy)
        assert evaluated_rows(whole) == evaluated_rows(split)
        if strategy == "beam":
            assert any(model["parent_hypothesis_ids"] for _, model, _ in evaluated_rows(whole)[8:])


def test_transition_features_and_lag_exclude_later_observations():
    first = tuple(range(1, 7))
    second = tuple(range(7, 13))
    third = tuple(range(13, 19))
    history = [first, second, first]
    values = features("transition", history, 8, 1, 7, "row", 0)
    assert values[6] > values[0]
    for domain in ("transition", "hypergraph", "autocorrelation", "entropy", "toroidal", "triangle"):
        base = features(domain, history, 8, 1, 21, "column", 0)
        assert len(base) == 43 and all(map(isfinite, base))
        assert features(domain, [*history, third], 8, 2, 21, "column", 0) == base


def test_control_replays_the_requested_search_strategy():
    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1))
        result = negative_control(db, budget=2, replicates=2, strategy="grid")
        assert result["strategy"] == "grid"
        assert result["candidates_per_search"] == 2
        assert len(result["null_max_fitness"]) == 2


@pytest.mark.parametrize(("domain", "seed", "budget"), [("all", 0, 16), ("frequency", 23, 5)])
def test_distributed_grid_matches_serial_and_merges_once(domain, seed, budget):
    from src.evo_loto.distributed_grid import merge, worker

    options = {"domain": domain, "seed": seed, "budget": budget}
    with closing(connect(":memory:")) as distributed, closing(connect(":memory:")) as serial:
        for db in (distributed, serial):
            load_draws(db, date(2026, 1, 1))
        first, second = (worker(distributed, shard, **options) for shard in range(2))
        with pytest.raises(ValueError, match="both grid shards"):
            merge(distributed, [first], **options)
        assert distributed.execute("SELECT COUNT(*) FROM trials").fetchone() == (0,)
        assert merge(distributed, [second, first], **options) == {"inserted": budget, "cursor": budget}
        assert merge(distributed, [first, second], **options) == {"inserted": 0, "cursor": budget}
        assert worker(distributed, 0, **options)["body"]["start"] == budget
        run(serial, strategy="grid", **options)
        query = "SELECT cursor, model_id, metrics FROM trials ORDER BY cursor"
        assert distributed.execute(query).fetchall() == serial.execute(query).fetchall()


@pytest.mark.parametrize("strategy", ["beam", "evolution"])
def test_distributed_parent_selection_matches_serial_across_generation_boundaries(strategy):
    from src.evo_loto.distributed_grid import merge, worker

    options = {"domain": "frequency", "seed": 7, "strategy": strategy}
    with closing(connect(":memory:")) as distributed, closing(connect(":memory:")) as serial:
        for db in (distributed, serial):
            load_draws(db, date(2026, 1, 1))
        for boundary in (8, 16):
            packets = [worker(distributed, shard, **options) for shard in (0, 1)]
            assert merge(distributed, packets, **options) == {"inserted": 8, "cursor": boundary}
            assert merge(distributed, packets, **options) == {"inserted": 0, "cursor": boundary}
        if strategy == "evolution":
            run(serial, budget=16, domain=options["domain"], seed=options["seed"], evolve=True)
        else:
            run(serial, budget=16, **options)
        query = "SELECT cursor, model_id, metrics FROM trials ORDER BY cursor"
        assert distributed.execute(query).fetchall() == serial.execute(query).fetchall()
        assert any(json.loads(payload)["parent_hypothesis_ids"]
                   for payload, in distributed.execute("SELECT hypothesis FROM trials WHERE cursor>=8"))



def test_distributed_bayesian_matches_serial_with_partial_generations():
    from src.evo_loto.distributed_grid import merge, worker

    options = {"domain": "frequency", "seed": 11, "strategy": "bayesian"}
    with closing(connect(":memory:")) as distributed, closing(connect(":memory:")) as serial:
        for db in (distributed, serial):
            load_draws(db, date(2026, 1, 1))
        for budget, count, cursor in ((5, 5, 5), (8, 3, 8), (8, 8, 16), (8, 2, 18), (8, 0, 18)):
            batch_options = {**options, "budget": budget}
            packets = [worker(distributed, shard, **batch_options) for shard in (0, 1)]
            assert merge(distributed, packets, **batch_options) == {"inserted": count, "cursor": cursor}
            assert merge(distributed, packets, **batch_options) == {"inserted": 0, "cursor": cursor}
        run(serial, budget=18, **options)
        query = "SELECT cursor, model_id, metrics FROM trials ORDER BY cursor"
        assert distributed.execute(query).fetchall() == serial.execute(query).fetchall()
