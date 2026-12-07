"""Past-only marginal calibration for the six main numbers."""
from collections import deque
from itertools import groupby
from math import fsum, isfinite, log, log1p

from .mathematics import UNIVERSE

UNIFORM = 6 / len(UNIVERSE)
CALIBRATION_PROTOCOL = "rank-bins-v1"
TRAINING_ROUNDS = 64
PRIOR_ROUNDS = 16
RELIABILITY_BINS = 100
BIN_SIZES = (9, 9, 9, 8, 8)
RANK_BINS = tuple(index for index, size in enumerate(BIN_SIZES) for _ in range(size))


def rank_groups(scores):
    if len(scores) != len(UNIVERSE) or not all(map(isfinite, scores)):
        raise ValueError("calibration requires 43 finite scores")
    order = sorted(range(len(scores)), key=lambda index: -scores[index])
    position = 0
    for _, group in groupby(order, key=scores.__getitem__):
        indices = tuple(group)
        end = position + len(indices)
        yield indices, RANK_BINS[position:end]
        position = end


class RankCalibrator:
    """Estimate each rank bin's hit rate with a fair-draw prior."""

    def __init__(self):
        self._observations: deque[list[float]] = deque(maxlen=TRAINING_ROUNDS)

    @property
    def training_rounds(self):
        return len(self._observations)

    def probabilities(self, scores):
        rates = [
            (fsum(observed[index] for observed in self._observations) + PRIOR_ROUNDS * size * UNIFORM)
            / ((self.training_rounds + PRIOR_ROUNDS) * size)
            for index, size in enumerate(BIN_SIZES)
        ]
        probabilities = [0.] * len(UNIVERSE)
        for indices, bins in rank_groups(scores):
            probability = fsum(rates[band] for band in bins) / len(bins)
            for index in indices:
                probabilities[index] = probability
        return probabilities

    def observe(self, scores, actual):
        positives = set(actual)
        hit_counts = [0.] * len(BIN_SIZES)
        for indices, bins in rank_groups(scores):
            # Tied scores share their labels across rank positions, including bin boundaries.
            weight = sum(index + 1 in positives for index in indices) / len(bins)
            for band in bins:
                hit_counts[band] += weight
        self._observations.append(hit_counts)


def warm_up(model, draws, stop, *, train_window=None):
    calibrator = RankCalibrator()
    prefix = [draw[2] for draw in draws[:max(0, stop - TRAINING_ROUNDS)]]
    for draw in draws[len(prefix):stop]:
        training = prefix[-train_window:] if train_window is not None else prefix
        calibrator.observe(model.fit(training).predict_scores(), draw[2])
        prefix.append(draw[2])
    return calibrator


class ProbabilityEvaluation:
    """Accumulate marginal scores and fixed-width reliability bins."""

    def __init__(self, protocol=CALIBRATION_PROTOCOL):
        self.protocol = protocol
        self.draws = 0
        self.brier = 0.
        self.log_loss = 0.
        self.bins = [[0., 0., 0] for _ in range(RELIABILITY_BINS)]

    def add(self, probabilities, actual):
        if (len(probabilities) != len(UNIVERSE)
                or not all(0 < probability < 1 for probability in probabilities)):
            raise ValueError("expected 43 marginal probabilities strictly between zero and one")
        self.draws += 1
        positives = set(actual)
        for n, probability in zip(UNIVERSE, probabilities, strict=True):
            outcome = int(n in positives)
            self.brier += (probability - outcome) ** 2
            self.log_loss -= log(probability) if outcome else log1p(-probability)
            band = self.bins[int(probability * RELIABILITY_BINS)]
            band[0] += probability
            band[1] += outcome
            band[2] += 1

    def summary(self):
        if not self.draws:
            raise ValueError("no probability forecasts to evaluate")
        count = self.draws * len(UNIVERSE)
        return {
            "protocol": self.protocol,
            "draws": self.draws,
            "brier": self.brier / count,
            "log_loss": self.log_loss / count,
            "uniform_brier": UNIFORM * (1 - UNIFORM),
            "uniform_log_loss": -UNIFORM * log(UNIFORM) - (1 - UNIFORM) * log1p(-UNIFORM),
            "ece": sum(abs(predicted - actual) for predicted, actual, _ in self.bins) / count,
            "reliability": [
                {"lower": index / RELIABILITY_BINS, "upper": (index + 1) / RELIABILITY_BINS, "count": int(n),
                 "mean_probability": predicted / n, "observed_rate": actual / n}
                for index, (predicted, actual, n) in enumerate(self.bins) if n
            ],
        }
