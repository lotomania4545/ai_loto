from math import fsum

import pytest

from src.evo_loto.calibration import TRAINING_ROUNDS, UNIFORM, ProbabilityEvaluation, RankCalibrator
from src.evo_loto.evaluation import walk_forward
from src.evo_loto.models import Model, generate


def test_calibration_preserves_marginal_mass_and_ties():
    calibrator = RankCalibrator()
    scores = [43 - index for index in range(43)]
    assert calibrator.probabilities(scores) == pytest.approx([UNIFORM] * 43)
    for _ in range(TRAINING_ROUNDS + 1):
        calibrator.observe(scores, tuple(range(1, 7)))
    assert calibrator.training_rounds == TRAINING_ROUNDS
    probabilities = calibrator.probabilities(scores)
    assert probabilities[0] > UNIFORM > probabilities[-1] > 0
    assert fsum(probabilities) == pytest.approx(6)
    assert calibrator.probabilities([1.] * 43) == pytest.approx([UNIFORM] * 43)
    with pytest.raises(ValueError):
        calibrator.probabilities([float("nan")] * 43)


def test_probability_metrics_match_uniform_null():
    metrics = ProbabilityEvaluation()
    metrics.add([UNIFORM] * 43, (2, 11, 14, 21, 25, 37))
    summary = metrics.summary()
    assert summary["brier"] == pytest.approx(summary["uniform_brier"])
    assert summary["log_loss"] == pytest.approx(summary["uniform_log_loss"])
    assert summary["ece"] == pytest.approx(0)
    assert summary["reliability"][0]["count"] == 43


def test_walk_forward_does_not_calibrate_on_target(monkeypatch):
    draws = [(index + 1, None, (1, 2, 3, 4, 5, 6), 43, {}) for index in range(34)]
    model = Model(generate(17, 0))
    prior = draws[:32]
    target = draws[32]
    recorded = []
    original = ProbabilityEvaluation.add

    def capture(metrics, probabilities, actual):
        recorded.append(probabilities)
        original(metrics, probabilities, actual)

    monkeypatch.setattr(ProbabilityEvaluation, "add", capture)
    expected = walk_forward(model, [*prior, target], 32, 33, 2, replicates=9)
    replay = walk_forward(model, [*prior, target, (34, None, (7, 8, 9, 10, 11, 12), 43, {})],
                          32, 33, 2, replicates=9)
    assert expected == replay
    assert expected["probability_metrics"]["brier"] < expected["probability_metrics"]["uniform_brier"]
    changed_target = (33, None, (7, 8, 9, 10, 11, 12), 43, {})
    changed = walk_forward(model, [*prior, changed_target], 32, 33, 2, replicates=9)
    assert recorded[0] == recorded[1] == recorded[2]
    assert changed["probability_metrics"]["brier"] > expected["probability_metrics"]["brier"]
