import json
from contextlib import closing
from datetime import date

import pytest

from src.evo_loto.experiments import negative_control
from src.evo_loto.research import evaluate_holdout, ranking, run, status
from src.evo_loto.storage import connect, version
from tests.test_prospective_research import load_draws
from tests.test_research_resume import evaluated_rows


def rung_results(db):
    return db.execute("SELECT cursor,rung,metrics FROM halving_rungs ORDER BY cursor,rung").fetchall()


def test_halving_resumes_during_promotion_and_from_partial_cohort():
    with closing(connect(":memory:")) as whole, closing(connect(":memory:")) as split:
        for db in (whole, split):
            load_draws(db, date(2026, 1, 1))
        options = {"strategy": "grid", "domain": "transition", "allocation": "halving", "seed": 37}
        run(whole, budget=8, workers=3, **options)
        run(split, budget=3, **options)
        assert rung_results(split) == []

        def interrupted():
            return len(rung_results(split)) == 1

        result = run(split, budget=5, stop_requested=interrupted, **options)
        assert result["processed"] == 5
        assert result["stop"] == "interrupted"
        assert len(rung_results(split)) == 1
        result = run(split, budget=1, **options)
        assert result["cursor"] == 9
        assert evaluated_rows(whole) == evaluated_rows(split)[:8]
        assert rung_results(whole) == rung_results(split)
        assert status(whole)["halving_rungs"] == {1: 4, 2: 2}
        assert len(ranking(whole, version(whole))) == 2
        assert {json.loads(metrics)["draws"] for _, stage, metrics in rung_results(whole)
                if stage == 1} == {12}
        assert len(evaluate_holdout(whole)["holdout"]["distribution"]) == 7


def test_halving_finalizes_a_short_grid_cohort_without_generating_more():
    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1))
        options = {"domain": "transition", "strategy": "grid", "allocation": "halving"}
        result = run(db, budget=18, **options)
        assert result["stop"] == "space_exhausted"
        assert result["cursor"] == 18
        assert status(db)["halving_rungs"] == {1: 9, 2: 5}
        assert run(db, budget=8, **options)["processed"] == 0
        assert status(db)["halving_rungs"] == {1: 9, 2: 5}


def test_halving_replays_complete_cohorts_in_negative_control():
    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1))
        result = negative_control(db, budget=8, replicates=2, strategy="grid", allocation="halving")
        assert result["allocation"] == "halving"
        assert len(result["null_max_fitness"]) == 2
        with pytest.raises(ValueError, match="multiple of eight"):
            negative_control(db, budget=7, replicates=2, allocation="halving")


def test_halving_resume_accounts_for_cpu_cost_of_promotion():
    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1))
        run(db, budget=8, strategy="grid", allocation="halving")
        db.execute("UPDATE halving_rungs SET seconds = 60")
        db.commit()
        result = run(db, budget=8, strategy="grid", allocation="halving", monthly_minutes=1)
        assert result["stop"] == "resource_budget"
        assert result["processed"] == 0
