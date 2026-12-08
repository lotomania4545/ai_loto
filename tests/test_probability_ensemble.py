import json
from contextlib import closing
from datetime import datetime, timedelta
from itertools import combinations
from random import Random
from zoneinfo import ZoneInfo

import pytest

from src.evo_loto.ensemble import PROBABILITY_METHOD, Ensemble, load_model
from src.evo_loto.models import Model, generate
from src.evo_loto.prediction import predict, settle
from src.evo_loto.research import evaluate_holdout, run
from src.evo_loto.storage import canonical, connect, now
from src.evo_loto.ticket_sets import optimize_tickets, pair_effects
from tests.test_prospective_research import load_draws


def test_probability_cache_matches_cold_fit_and_survives_rewind():
    specs = [Model(generate(7, i)).serialize() for i in range(2)]
    rng = Random(811)
    history = [tuple(sorted(rng.sample(range(1, 44), 6))) for _ in range(70)]
    ensemble = Ensemble(specs, "probability", "pair").fit(history[:63])
    for end in (64, 65, 66, 59, 68):
        fitted = ensemble.fit(history[:end])
        cold = Ensemble(specs, "probability", "pair").fit(history[:end])
        marginals = fitted.predict_scores()
        assert marginals == cold.predict_scores()
        assert sum(marginals) == pytest.approx(6)
        assert all(0 < value < 1 for value in marginals)
    payload = json.loads(canonical(ensemble.serialize()))
    assert load_model(payload).fit(history[:68]).predict_scores() == ensemble.predict_scores()
    payload["ticket_policy"] = "rank"
    with pytest.raises(ValueError, match="checksum"):
        load_model(payload)


def test_ticket_optimizer_uses_pair_dependence_and_produces_distinct_tickets():
    left = tuple(range(1, 7))
    right = tuple(range(7, 13))
    scores = [0.14] * 43
    history = [left, right] * 32
    effects = pair_effects(history, tuple(range(1, 15)))
    assert effects[1, 2] > effects[1, 7]
    winners = optimize_tickets(scores, history, 5)
    assert winners[0] in (left, right)
    assert len(set(winners)) == 5
    assert all(len(set(ticket)) == 6 for ticket in winners)
    assert all(pair in effects for pair in combinations(winners[0], 2))


def test_holdout_saves_three_matched_ensemble_treatments():
    with closing(connect(":memory:")) as db:
        load_draws(db, datetime.now().date())
        run(db, budget=4)
        result = evaluate_holdout(db, 7, 2, "probability", "pair")["holdout"]
        assert result["probability_metrics"]["protocol"] == PROBABILITY_METHOD
        for trial in (result["rank_ensemble"], result["same_mode_rank_tickets"],
                      result["single_model"]["metrics"]):
            assert result["start_round"] == trial["start_round"]
            assert result["end_round"] == trial["end_round"]
            assert result["baseline_mean"] == trial["baseline_mean"]
        assert result["probability_metrics"] == result["same_mode_rank_tickets"]["probability_metrics"]


def test_forecast_saves_native_marginals_and_settles_them():
    tokyo = ZoneInfo("Asia/Tokyo")
    cutoff = datetime.now(tokyo).replace(hour=23, minute=59, second=59, microsecond=999999)
    with closing(connect(":memory:")) as db:
        load_draws(db, cutoff.date() - timedelta(days=1))
        run(db, budget=4)
        forecast = predict(db, cutoff.isoformat(), commit="fixture", ensemble_members=2,
                           ensemble_mode="probability", ticket_policy="pair")
        assert forecast["model"]["ticket_policy"] == "pair"
        assert forecast["marginals"]["protocol"] == PROBABILITY_METHOD
        assert sum(forecast["marginals"]["main_number_probabilities"]) == pytest.approx(6)
        assert predict(db, cutoff.isoformat()) == forecast
        db.execute("INSERT INTO draws VALUES (?,?,?,?,?,?,?,?)",
                   (65, cutoff.date().isoformat(), canonical([1, 2, 3, 4, 5, 6]),
                    7, "{}", "fixture", "", now()))
        db.commit()
        assert settle(db) == 1
        outcome = json.loads(db.execute("SELECT payload FROM outcomes").fetchone()[0])
        assert outcome["probability_metrics"]["protocol"] == PROBABILITY_METHOD
