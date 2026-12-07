from contextlib import closing
from datetime import date
from itertools import product
from math import isfinite

import pytest

from src.evo_loto.ensemble import Ensemble, load_model
from src.evo_loto.evaluation import walk_forward
from src.evo_loto.models import Model, generate
from src.evo_loto.research import evaluate_holdout, run
from src.evo_loto.storage import connect, history
from src.evo_loto.ticket_sets import optimize_tickets, pair_effects, triple_effects
from src.evo_loto.ticket_shapes import shape_effects, shape_key
from tests.test_prospective_research import load_draws


def test_third_order_effect_distinguishes_equal_pair_marginals():
    draws = [(1 + x, 3 + y, 5 + z, 11, 12, 13)
             for x, y, z in product((0, 1), repeat=3) if (x + y + z) % 2 == 0] * 16
    shortlist = tuple(range(1, 15))
    pairs = pair_effects(draws, shortlist)
    assert pairs[1, 5] == pairs[1, 6]
    assert pairs[3, 5] == pairs[3, 6]
    triples = triple_effects(draws, shortlist)
    assert triples[1, 3, 5] > triples[1, 3, 6]


def test_geometry_distinguishes_line_and_spread_with_finite_reference():
    line = (1, 2, 3, 4, 5, 6)
    spread = (1, 7, 22, 28, 36, 42)
    assert shape_key(line) == (0, 3)
    assert shape_key(spread)[0] > 0
    neutral = shape_effects([])
    assert all(value == 0 for value in neutral.values())
    effects = shape_effects([line] * 64)
    assert effects[shape_key(line)] > effects[shape_key(spread)]
    assert all(isfinite(value) for value in effects.values())


@pytest.mark.parametrize("policy", ["triple", "shape"])
def test_shape_policies_round_trip_and_exclude_later_draws(policy):
    specs = [Model(generate(7, i)).serialize() for i in range(2)]
    model = Ensemble(specs, "probability", policy)
    restored = load_model(model.serialize())
    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1))
        draws = history(db)
    expected = walk_forward(model, draws, 22, 25, 2, replicates=3)
    altered = draws[:25] + list(reversed(draws[25:]))
    assert expected == walk_forward(restored, altered, 22, 25, 2, replicates=3)
    output = optimize_tickets([0.14] * 43, [draw[2] for draw in draws[:22]], 5, policy)
    assert len(set(output)) == 5
    assert all(len(set(ticket)) == 6 for ticket in output)


def test_triples_holdout_has_matched_shape_and_pair_comparators():
    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1))
        run(db, budget=4)
        result = evaluate_holdout(db, seed=2, ensemble_members=2, ensemble_mode="probability",
                                  ticket_policy="triple")["holdout"]
        for key in ("same_mode_pair_tickets", "same_mode_shape_tickets", "same_mode_rank_tickets"):
            comparison = result[key]
            assert comparison["start_round"] == result["start_round"]
            assert comparison["end_round"] == result["end_round"]
            assert comparison["baseline_mean"] == result["baseline_mean"]
