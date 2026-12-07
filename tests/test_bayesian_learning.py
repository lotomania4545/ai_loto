from contextlib import closing
from datetime import date
from math import isfinite

import pytest

from src.evo_loto.bayesian import order_candidates
from src.evo_loto.evaluation import walk_forward
from src.evo_loto.learning import LEARNERS, design
from src.evo_loto.models import Model
from src.evo_loto.research import run
from src.evo_loto.search_spaces import grid_candidate, ml_candidate, space_size
from src.evo_loto.storage import connect
from tests.test_prospective_research import load_draws
from tests.test_research_resume import evaluated_rows


def test_bayesian_acquisition_uses_observed_fitness():
    left = grid_candidate(5, 0, "frequency", "")
    right = grid_candidate(5, 17, "frequency", "")
    assert order_candidates([right, left], [(left, 1.), (right, -1.)])[0] == left
    assert order_candidates([right, left], [(left, -1.), (right, 1.)])[0] == right


def test_bayesian_restart_preserves_adaptive_proposals():
    with closing(connect(":memory:")) as whole, closing(connect(":memory:")) as split:
        for db in (whole, split):
            load_draws(db, date(2026, 1, 1))
        options = {"seed": 73, "domain": "frequency", "strategy": "bayesian"}
        run(whole, budget=16, workers=2, **options)
        run(split, budget=11, **options)
        run(split, budget=5, **options)
        assert evaluated_rows(whole) == evaluated_rows(split)
        assert run(split, budget=8, **options)["stop"] == "space_exhausted"
        ids = [spec["hypothesis_id"] for _, spec, _ in evaluated_rows(split)]
        assert len(set(ids)) == len(ids) == space_size("bayesian", "frequency")


@pytest.mark.parametrize("method", LEARNERS)
def test_learners_use_chronological_prefix_and_serialize(method):
    index = next(i for i in range(space_size("ml", "all"))
                 if ml_candidate(i, "").prediction_method == method)
    spec = ml_candidate(index, "")
    model = Model(spec)
    main = tuple(range(1, 7))
    other = tuple(range(7, 13))
    draws = [(i + 1, None, main if i % 2 else other, 43, {}) for i in range(34)]
    baseline = walk_forward(model, draws, 29, 32, seed=5, replicates=3, calibration=False)
    changed_future = [*draws[:32], (33, None, tuple(range(30, 36)), 43, {})]
    assert baseline == walk_forward(model, changed_future, 29, 32, seed=5,
                                    replicates=3, calibration=False)

    prefix = [draw[2] for draw in draws[:29]]
    restored = Model.deserialize(model.serialize()).fit(prefix)
    scores = restored.predict_scores()
    assert len(scores) == 43 and all(map(isfinite, scores))
    assert scores != [row[1] for row in design(prefix, spec.window, spec.temporal_lags[0])]
    assert scores == model.fit(prefix).predict_scores()
    assert len(set(restored.predict_candidates()[0])) == 6


def test_ml_search_runs_through_research_pipeline():
    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1), count=48)
        result = run(db, strategy="ml", budget=1)
        assert result["processed"] == 1
        spec = evaluated_rows(db)[0][1]
        assert spec["prediction_method"] == "logistic"
        with pytest.raises(ValueError, match="frequency"):
            run(db, strategy="ml", domain="triangle", budget=1)
