"""Small CPU-only learners trained from chronological draw prefixes."""
from math import exp, log

from .mathematics import UNIVERSE, features
from .tree_learning import TREE_COMPLEXITY, TREE_LEARNERS, gradient_boosting, random_forest

BASE_LEARNERS = ("logistic", "gaussian-nb")
LEARNERS = (*BASE_LEARNERS, *TREE_LEARNERS)
LEARNER_COMPLEXITY = dict.fromkeys(BASE_LEARNERS, 4) | TREE_COMPLEXITY
MIN_TRAINING_DRAWS = 8
MAX_TRAINING_DRAWS = 32


def design(history, window, lag):
    frequency = features("frequency", history, window, lag, 7, "row", 0)
    gap = features("gap", history, window, lag, 7, "row", 0)
    last = set(history[-lag]) if len(history) >= lag else set()
    return [(1., freq, age, float(n in last))
            for n, freq, age in zip(UNIVERSE, frequency, gap, strict=True)]


def logistic(rows, targets, forecast):
    weights = [log(6 / 37), 0., 0., 0.]
    for _ in range(8):
        intercept, frequency, gap, recent = weights
        delta_intercept = delta_frequency = delta_gap = delta_recent = 0.
        for (_, freq, age, last), label in zip(rows, targets, strict=True):
            score = intercept + frequency * freq + gap * age + recent * last
            residual = 1 / (1 + exp(-score)) - label
            delta_intercept += residual
            delta_frequency += residual * freq
            delta_gap += residual * age
            delta_recent += residual * last
        gradient = (delta_intercept, delta_frequency, delta_gap, delta_recent)
        weights = [weight - (delta / len(rows) + (0.02 * weight if index else 0.))
                   for index, (weight, delta) in enumerate(zip(weights, gradient, strict=True))]
    intercept, frequency, gap, recent = weights
    return [intercept + frequency * freq + gap * age + recent * last
            for _, freq, age, last in forecast]


def gaussian_nb(rows, targets, forecast):
    by_label = tuple([row[1:] for row, label in zip(rows, targets, strict=True) if label == category]
                     for category in (0, 1))
    summaries = []
    for examples in by_label:
        moments = []
        for values in zip(*examples, strict=True):
            mean = sum(values) / len(values)
            variance = sum((value - mean) ** 2 for value in values) / len(values) + 0.01
            moments.append((mean, variance))
        summaries.append(moments)

    def likelihood(values, moments):
        return -0.5 * sum(log(var) + (value - mean) ** 2 / var
                          for value, (mean, var) in zip(values, moments, strict=True))

    negative, positive = summaries
    return [log(6 / 37) + likelihood(row[1:], positive) - likelihood(row[1:], negative)
            for row in forecast]


def predict_learned(method, history, window, lag):
    forecast = design(history, window, lag)
    first = max(lag + 3, len(history) - MAX_TRAINING_DRAWS)
    if len(history) - first < MIN_TRAINING_DRAWS:
        return [row[1] for row in forecast]
    rows = []
    labels: list[int] = []
    for index in range(first, len(history)):
        # A row's labels come from index, but its predictors stop strictly before it.
        prefix = history[max(0, index - window - lag):index]
        rows.extend(design(prefix, window, lag))
        actual = set(history[index])
        labels.extend(int(number in actual) for number in UNIVERSE)
    learners = {"logistic": logistic, "gaussian-nb": gaussian_nb,
                "random-forest": random_forest, "gradient-boosting": gradient_boosting}
    return learners[method](rows, labels, forecast)
