from contextlib import closing
from datetime import date
from random import Random

import pytest

from src.evo_loto.adaptive_search import accept, bandit_plan, grid_index, grid_vector, particle_step
from src.evo_loto.experiments import negative_control
from src.evo_loto.research import run
from src.evo_loto.search_spaces import grid_size
from src.evo_loto.storage import connect
from tests.test_prospective_research import load_draws
from tests.test_research_resume import evaluated_rows


@pytest.mark.parametrize("domain", ["all", "frequency", "lattice"])
def test_grid_coordinates_are_reversible(domain):
    assert all(grid_index(grid_vector(i, domain), domain) == i for i in range(grid_size(domain)))


def test_annealing_can_accept_a_decline_and_differential_rejects_it():
    assert accept("anneal", 1, 0.99, 1, Random(1))
    assert not accept("anneal", 1, 0, 1000, Random(1))
    assert not accept("differential", 1, 0.99, 1, Random(1))
    assert accept("differential", 1, 1.01, 1, Random(1))


@pytest.mark.parametrize(("strategy", "allocation"), [("anneal", "fixed"), ("differential", "halving"),
                                                             ("particle", "halving"), ("bandit", "fixed")])
def test_adaptive_optimizers_resume_mid_cohort_and_exhaust_grid(strategy, allocation):
    with closing(connect(":memory:")) as whole, closing(connect(":memory:")) as split:
        for db in (whole, split):
            load_draws(db, date(2026, 1, 1))
        options = {"seed": 17, "domain": "frequency", "strategy": strategy, "allocation": allocation}
        final = run(whole, budget=24, workers=3, **options)
        run(split, budget=11, **options)
        result = run(split, budget=13, workers=2, **options)
        assert result["cursor"] == final["cursor"] == 18
        assert result["stop"] == final["stop"] == "space_exhausted"
        rows = evaluated_rows(whole)
        assert rows == evaluated_rows(split)
        assert len({entry[1]["hypothesis_id"] for entry in rows}) == 18
        query = "SELECT boundary,payload FROM optimizer_cohorts ORDER BY boundary"
        assert whole.execute(query).fetchall() == split.execute(query).fetchall()
        assert run(split, budget=1, **options)["processed"] == 0


def test_adaptive_optimizer_is_available_in_negative_control():
    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1))
        result = negative_control(db, budget=10, replicates=2, strategy="anneal")
        assert result["strategy"] == "anneal"
        assert result["candidates_per_search"] == 10
        assert len(result["null_max_fitness"]) == 2
        assert db.execute("SELECT COUNT(*) FROM optimizer_cohorts").fetchone() == (0,)


def test_particle_updates_velocity_towards_global_best():
    proposal, velocity = particle_step(0, 0, 12, [0., 0., 0.], "frequency", Random(2))
    assert 0 < proposal < 18
    assert velocity[1] > 0
    assert velocity[0] == velocity[2] == 0


def test_bandit_explores_then_prefers_stronger_arm_given_equal_trials():
    initial = bandit_plan("all", 8, None, [], set(), Random(1))
    assert len({grid_vector(i, "all")[0] for i in initial["proposals"]}) == 8
    initial["proposals"] = []
    initial["arms"] = [[10, 0.] for _ in initial["arms"]]
    initial["arms"][5][1] = 10.
    proposed = bandit_plan("all", 1, initial, [], set(), Random(1))
    assert grid_vector(proposed["proposals"][0], "all")[0] == 5
