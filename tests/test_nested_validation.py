from contextlib import closing
from datetime import date

import pytest

from src.evo_loto.evaluation import walk_forward
from src.evo_loto.models import Model, generate
from src.evo_loto.nested_validation import NESTED_PROTOCOL, nested_validation
from src.evo_loto.research import evaluate_holdout, run
from src.evo_loto.storage import canonical, connect, history
from tests.test_prospective_research import load_draws


def test_rolling_window_limits_every_prediction_and_calibration_fit():
    class RecordingModel(Model):
        def __init__(self):
            super().__init__(generate(1, 0))
            self.inputs = []

        def fit(self, training):
            self.inputs.append(tuple(training))
            return super().fit(training)

    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1), count=85)
        draws = history(db)
    model = RecordingModel()
    start, end, window = 70, 74, 12
    metrics = walk_forward(model, draws, start, end, seed=17, replicates=3, train_window=window)
    expected = [tuple(row[2] for row in draws[max(0, index-window):index])
                for index in range(start - 64, end)]
    assert model.inputs == expected
    assert metrics["train_window"] == window
    assert metrics["probability_metrics"]["draws"] == 4
    with pytest.raises(ValueError, match="training window"):
        walk_forward(model, draws, start, end, seed=17, train_window=0)


def test_nested_never_selects_on_its_outer_fold_or_reserved_rounds():
    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1), count=64)
        kwargs = {"candidates": 3, "folds": 2, "inner_rounds": 8, "outer_rounds": 4, "train_window": 12}
        original = nested_validation(db, **kwargs)
        assert original == nested_validation(db, **kwargs)
        assert original["protocol"] == NESTED_PROTOCOL
        first, second = original["splits"]
        assert first["selection_end_round"] < first["outer"]["start_round"]
        assert first["outer"]["end_round"] + 1 == second["outer"]["start_round"]
        assert second["outer"]["end_round"] == 48  # newest 16 reserved
        assert db.execute("SELECT COUNT(*) FROM trials").fetchone() == (0,)
        assert db.execute("SELECT COUNT(*) FROM research_experiments").fetchone() == (1,)
        changed = canonical([1, 2, 3, 4, 5, 6])
        db.execute("UPDATE draws SET numbers=? WHERE round=64", (changed,))
        assert nested_validation(db, **kwargs) == original
        db.execute("UPDATE draws SET numbers=? WHERE round=?", (changed, first["outer"]["start_round"]))
        db.commit()
        updated = nested_validation(db, **kwargs)
        assert updated["id"] != original["id"]
        assert updated["splits"][0]["hypothesis_id"] == first["hypothesis_id"]
        assert updated["splits"][0]["selection_mean"] == first["selection_mean"]


def test_holdout_rolling_window_is_frozen_for_all_comparators():
    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1))
        run(db, budget=4)
        metrics = evaluate_holdout(db, ensemble_members=2, ensemble_mode="probability",
                                   ticket_policy="pair", train_window=20)["holdout"]
        assert metrics["train_window"] == 20
        assert metrics["single_model"]["metrics"]["train_window"] == 20
        assert metrics["rank_ensemble"]["train_window"] == 20
        assert metrics["same_mode_rank_tickets"]["train_window"] == 20


@pytest.mark.parametrize("options", [{}, {"strategy": "random", "train_window": 20, "end_round": 64}])
def test_distributed_nested_matches_serial_and_rejects_incomplete_or_stale_results(options):
    from src.evo_loto.distributed import merge, worker

    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1), count=80)
        first, second = (worker(db, i, **options) for i in range(2))
        with pytest.raises(ValueError, match="missing"):
            merge(db, [first], **options)
        with pytest.raises(ValueError, match="checksum"):
            merge(db, [first, {**second, "checksum": ""}], **options)
        assert db.execute("SELECT COUNT(*) FROM research_experiments").fetchone() == (0,)
        expected = nested_validation(db, folds=2, **options)
        db.execute("DELETE FROM research_experiments")
        assert merge(db, [second, first, first], **options) == expected
        assert worker(db, 0, **options) == first
        assert merge(db, [first, second], **options) == expected
        db.execute("UPDATE draws SET numbers=? WHERE round=48", (canonical([1, 2, 3, 4, 5, 6]),))
        with pytest.raises(ValueError, match="identity"):
            merge(db, [first, second], **options)


def test_explicit_end_round_excludes_later_outcomes_and_preserves_reserve():
    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1), count=80)
        options = {"folds": 2, "end_round": 60, "candidates": 2}
        result = nested_validation(db, **options)
        assert result["splits"][-1]["outer"]["end_round"] == 60
        with pytest.raises(ValueError, match="final reserve"):
            nested_validation(db, folds=2, end_round=65)
        db.execute("UPDATE draws SET numbers=? WHERE round=61", (canonical([1, 2, 3, 4, 5, 6]),))
        assert nested_validation(db, **options) == result


@pytest.mark.parametrize("registered_protocol", ["walk-v5", "walk-v6", "walk-v7", "walk-v8", "walk-v9", "walk-v10", "walk-v11", "walk-v12", "walk-v13"])
def test_preregistered_comparison_requires_future_draws_and_resolves_once(
        monkeypatch, tmp_path, registered_protocol):
    import sqlite3

    from src.evo_loto import cli, preregistered

    monkeypatch.setattr(preregistered, "now", lambda: "2026-01-01T00:00:00+00:00")
    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1))
        with pytest.raises(ValueError, match="immediately"):
            preregistered.register(db, 64, "random", "coverage")
        with monkeypatch.context() as registration:
            registration.setattr(preregistered, "PROTOCOL", registered_protocol)
            plan = preregistered.register(db, 65, "random", "coverage")
        with pytest.raises(ValueError, match="already covers"):
            preregistered.register(db, 65, "coverage", "grid")
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            db.execute("DELETE FROM research_experiments WHERE id=?", (plan["id"],))
        db.rollback()
        assert preregistered.resolve(db, plan["id"])["earliest_resolution_round"] == 96
        db.execute("DELETE FROM draws")
        load_draws(db, date(2026, 2, 2), count=96)
        output = tmp_path / "weekly.md"
        cli.report(db, output)
        assert "未確定" in output.read_text()
        monkeypatch.setattr(cli, "ingest", lambda *_: {"rejected": 0})
        args = cli.parser().parse_args(["data", "update"])
        catalog = preregistered.CATALOGS
        monkeypatch.setattr(preregistered, "CATALOGS", {})
        blocked, = cli.dispatch(db, args)["comparisons"]
        assert blocked["status"] == "blocked"
        cli.report(db, output)
        assert "評価保留" in output.read_text()
        assert blocked["reason"] in output.read_text()
        monkeypatch.setattr(preregistered, "CATALOGS", catalog)
        db.commit()
        result, = cli.dispatch(db, args)["comparisons"]
        assert cli.dispatch(db, args)["comparisons"] == []
        cli.report(db, output)
        assert "第65〜80回、random / coverage。平均一致" in output.read_text()
        assert "評価保留" not in output.read_text()
        assert result["status"] == "resolved"
        assert {item["research_protocol"] for item in result["evaluations"]} == {registered_protocol}
        assert result["first_round"] == 65
        assert result["end_round"] == 80
        assert result["evaluations"][0]["splits"][0]["outer"]["start_round"] == 65
        assert preregistered.resolve(db, plan["id"]) == result


@pytest.mark.parametrize("domain", ["gap_survival", "haar_detail", "pagerank", "markov_transition", "dct_smooth"])
def test_new_temporal_features_respect_lag_and_run_through_search(domain):
    from src.evo_loto.mathematics import features

    draws = [(1, 2, 3, 4, 5, 6), (7, 8, 9, 10, 11, 12),
             (1, 2, 3, 4, 5, 6), (1, 2, 3, 4, 5, 6)]
    previous = features(domain, draws, 4, 1, 7, "row", 0)
    assert len(previous) == 43
    assert features(domain, [*draws, (38, 39, 40, 41, 42, 43)], 4, 2, 7, "row", 0) == previous
    if domain == "haar_detail":
        assert previous[0] > 0 > previous[6]
    elif domain == "gap_survival":
        assert previous[0] == pytest.approx((1 + 6 / 43) / 3)
    elif domain == "pagerank":
        assert sum(previous) == pytest.approx(1)
        assert previous[:6] == pytest.approx([1/6] * 6)
        assert previous[6:] == [0.] * 37
    elif domain == "markov_transition":
        assert sum(previous) == pytest.approx(1)
        assert previous[0] > previous[-1] > 0
        assert features(domain, draws[:1], 4, 1, 7, "row", 0) == pytest.approx([1/43] * 43)
    else:
        assert previous[:6] == pytest.approx([1.] * 6)
        assert previous[6:] == pytest.approx([0.] * 37, abs=1e-12)
    with closing(connect(":memory:")) as db:
        load_draws(db, date(2026, 1, 1))
        result = run(db, domain=domain, strategy="grid", budget=2)
        assert result["processed"] == 2


@pytest.mark.parametrize(("strategy", "expected"), [
    ("coverage", "304708d1b3e9d831516db5288dd5dba1b27cea221043e057d998674d4bd57881"),
    ("grid", "7b09a973a32e6d50b5558b2d47fd2557adb87445cd6429de8a00d2ae7cc8a391"),
    ("random", "a1ebf2f1d02a24f55a1eaffc94be201bfb7fd19f505b7c79e805f211e247210d"),
])
def test_legacy_nested_candidates_match_previous_revision(strategy, expected):
    from src.evo_loto.nested_validation import WALK_V5_DOMAINS
    from src.evo_loto.search_spaces import candidate
    from src.evo_loto.storage import digest

    identifiers = [candidate(strategy, 0, i, "all", (), "", catalog=WALK_V5_DOMAINS).hypothesis_id
                   for i in range(24)]
    assert digest(identifiers) == expected



def test_change_point_scores_are_signed_and_past_only():
    from src.evo_loto.mathematics import features

    older = (1, 2, 3, 4, 5, 6)
    newer = (7, 8, 9, 10, 11, 12)
    draws = [older] * 4 + [newer] * 4
    scores = features("change_point", draws, 8, 1, 7, "row", 0)
    assert scores[:6] == pytest.approx([-2**0.5] * 6)
    assert scores[6:12] == pytest.approx([2**0.5] * 6)
    assert scores[12:] == [0.] * 31
    assert features("change_point", [*draws, older], 8, 2, 7, "row", 0) == scores
    assert features("change_point", draws[:7], 8, 1, 7, "row", 0) == [0.] * 43



def test_autoregression_learns_alternation_from_past_pairs():
    from src.evo_loto.mathematics import features

    odd = (1, 2, 3, 4, 5, 6)
    even = (7, 8, 9, 10, 11, 12)
    draws = [odd, even] * 4
    scores = features("autoregression", draws, 8, 1, 7, "row", 0)
    assert scores[:6] == pytest.approx([15 / 19] * 6)
    assert scores[6:12] == pytest.approx([4 / 19] * 6)
    assert scores[12:] == [0.] * 31
    assert features("autoregression", [*draws, odd], 8, 2, 7, "row", 0) == scores
    assert features("autoregression", [odd], 8, 1, 7, "row", 0) == [1.] * 6 + [0.] * 37



def test_local_level_filter_updates_only_from_eligible_draws():
    from src.evo_loto.mathematics import features

    first = (1, 2, 3, 4, 5, 6)
    second = (7, 8, 9, 10, 11, 12)
    base = 6 / 43
    gain = 101 / 201
    scores = features("local_level", [first], 8, 1, 7, "row", 0)
    assert scores[:6] == pytest.approx([base + gain * (1 - base)] * 6)
    assert scores[6:] == pytest.approx([base * (1 - gain)] * 37)
    updated = features("local_level", [first, second], 8, 1, 7, "row", 0)
    assert updated[6] > scores[6]
    assert updated[0] < scores[0]
    assert sum(updated) == pytest.approx(6)
    assert features("local_level", [first, second], 8, 2, 7, "row", 0) == scores



def test_hidden_markov_filters_only_past_draws_and_forecasts_next_state():
    from src.evo_loto.mathematics import features

    first = (1, 2, 3, 4, 5, 6)
    second = (7, 8, 9, 10, 11, 12)
    base = 6 / 43
    scores = features("hidden_markov", [first], 8, 1, 7, "row", 0)
    assert scores[:6] == pytest.approx([base * (0.5 + 0.05 + 0.9 * 0.75)] * 6)
    assert all(base * 0.5 < score < base for score in scores[6:])
    assert features("hidden_markov", [first, second], 8, 2, 7, "row", 0) == scores
    updated = features("hidden_markov", [first, second], 8, 1, 7, "row", 0)
    assert updated[6] > scores[6]
    assert updated[0] < scores[0]
