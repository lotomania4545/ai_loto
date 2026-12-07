from contextlib import closing
from datetime import date

import pytest

from src.evo_loto.models import Model
from src.evo_loto.research import run
from src.evo_loto.search_spaces import ml_candidate, space_size
from src.evo_loto.storage import connect
from src.evo_loto.tree_learning import fit_tree, gradient_boosting, random_forest
from tests.test_prospective_research import load_draws
from tests.test_research_resume import evaluated_rows


def test_tree_respects_minimum_leaf_and_finds_a_split():
    negative = (1., 0., 0., 0.)
    positive = (1., 1., 0., 0.)
    assert fit_tree([negative] * 16 + [positive] * 15, [0] * 16 + [1] * 15, 2).left is None
    tree = fit_tree([negative] * 16 + [positive] * 16, [0] * 16 + [1] * 16, 2)
    assert tree.score(negative) == 0
    assert tree.score(positive) == 1


@pytest.mark.parametrize("learner", [random_forest, gradient_boosting])
def test_tree_ensembles_learn_repeatable_signal(learner):
    records = [(1., float(i < 6), float(i < 6), float(i < 6)) for i in range(43)]
    targets = [int(i < 6) for i in range(43)]
    forecast = [records[0], records[-1]]
    learned = learner(records * 8, targets * 8, forecast)
    assert learned[0] > learned[1]
    assert learned == learner(records * 8, targets * 8, forecast)
    assert learner(records * 8, [1 - label for label in targets] * 8, forecast)[0] < learned[0]


def test_tree_strategy_preserves_existing_ml_cursor_and_resumes():
    assert space_size("tree", "all") == 18
    assert space_size("ml", "all") == 36
    assert ml_candidate(17, "").prediction_method == "gaussian-nb"
    assert ml_candidate(18, "").hypothesis_id == ml_candidate(0, "", tree_only=True).hypothesis_id
    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1), count=48)
        first = run(db, strategy="tree", budget=1)
        second = run(db, strategy="tree", budget=1)
        assert first["cursor"] == 1 and second["cursor"] == 2
        methods = [spec["prediction_method"] for _, spec, _ in evaluated_rows(db)]
        assert methods == ["random-forest", "gradient-boosting"]
        assert Model(ml_candidate(0, "", tree_only=True)).get_complexity() == 16
