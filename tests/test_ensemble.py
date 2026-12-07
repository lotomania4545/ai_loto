import json
from contextlib import closing
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from src.evo_loto.champion import status
from src.evo_loto.ensemble import ENSEMBLE_METHOD, Ensemble, load_model, rank_scores
from src.evo_loto.models import Model, generate
from src.evo_loto.prediction import predict, settle
from src.evo_loto.research import evaluate_holdout, run
from src.evo_loto.storage import canonical, connect, now
from tests.test_prospective_research import load_draws


def test_ensemble_rank_ties_and_round_trip():
    assert rank_scores([0.] * 43) == [0.5] * 43
    specs = [Model(generate(7, i)).serialize() for i in range(3)]
    model = Ensemble(specs)
    history = [tuple(range(1, 7)), tuple(range(7, 13))]
    payload = json.loads(canonical(model.serialize()))
    restored = load_model(payload)
    assert restored.fit(history).predict_scores() == model.fit(history).predict_scores()
    tickets = restored.predict_candidates(5)
    assert len(set(tickets)) == 5
    assert all(len(set(ticket)) == 6 for ticket in tickets)
    payload["weights"] = [1, 0, 0]
    with pytest.raises(ValueError, match="checksum"):
        load_model(payload)


def test_holdout_compares_same_rounds_with_frozen_model_selection():
    with closing(connect(":memory:")) as db:
        today = datetime.now(ZoneInfo("Asia/Tokyo")).date()
        load_draws(db, today)
        run(db, budget=4)
        result = evaluate_holdout(db, seed=32, ensemble_members=2)
        held = result["holdout"]
        assert held["selection_end_round"] < held["start_round"]
        single = held["single_model"]["metrics"]
        assert (single["start_round"], single["end_round"]) == (held["start_round"], held["end_round"])
        assert single["baseline_mean"] == held["baseline_mean"]
        assert len(held["ensemble_definition"]["members"]) == 2
        assert db.execute("SELECT model_id FROM holdouts").fetchone() == (result["hypothesis_id"],)
        with pytest.raises(ValueError, match="overlaps"):
            evaluate_holdout(db, ensemble_members=2)


def test_ensemble_forecast_is_frozen_and_settled():
    with closing(connect(":memory:")) as db:
        cutoff = datetime.now(ZoneInfo("Asia/Tokyo")).replace(
            hour=23, minute=59, second=59, microsecond=999999)
        load_draws(db, cutoff.date() - timedelta(days=1))
        run(db, budget=4)
        forecast = predict(db, cutoff.isoformat(), commit="test", ensemble_members=2)
        assert forecast["model"]["prediction_method"] == ENSEMBLE_METHOD
        assert forecast["historical_selection_metrics"] is None
        assert status(db)["competitions"][0]["challenger"] == forecast["model"]["hypothesis_id"]
        assert predict(db, cutoff.isoformat(), seed=9) == forecast
        db.execute("INSERT INTO draws VALUES (?,?,?,?,?,?,?,?)",
                   (65, cutoff.date().isoformat(), canonical([1, 2, 3, 4, 5, 6]),
                    7, "{}", "fixture", "", now()))
        db.commit()
        assert settle(db) == 1
        outcome = json.loads(db.execute("SELECT payload FROM outcomes").fetchone()[0])
        assert outcome["competition"]["id"] == forecast["competition"]["id"]
        assert len(outcome["hits"]) == 5
