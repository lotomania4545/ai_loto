"""Bounded Gaussian-process UCB for mixed categorical/numeric hypotheses."""
from math import exp, sqrt

OBSERVATIONS = 24
PRIOR_SCALE = 0.2


def kernel(left, right):
    categorical = sum(getattr(left, name) != getattr(right, name) for name in
                      ("mathematical_domain", "representation", "formula_ast", "prediction_method"))
    numeric = ((left.width - right.width) / 10) ** 2
    numeric += ((left.window - right.window) / 64) ** 2
    numeric += sum(((a - b) / 3) ** 2 for a, b in zip(left.temporal_lags, right.temporal_lags, strict=True))
    return exp(-0.5 * numeric - categorical)


def forward(lower, vector):
    result: list[float] = []
    for index, (row, value) in enumerate(zip(lower, vector, strict=True)):
        result.append((value - sum(a * b for a, b in zip(row[:index], result, strict=True))) / row[index])
    return result


def order_candidates(candidates, observations):
    if not observations:
        return candidates
    points, fitness = zip(*observations, strict=True)
    lower: list[list[float]] = []
    for i, point in enumerate(points):
        row: list[float] = []
        for j in range(i):
            covariance = kernel(point, points[j])
            covariance -= sum(a * b for a, b in zip(row, lower[j][:j], strict=True))
            row.append(covariance / lower[j][j])
        row.append(sqrt(1.05 - sum(value * value for value in row)))
        lower.append(row)
    weights = forward(lower, [score / PRIOR_SCALE for score in fitness])

    def acquisition(candidate):
        projected = forward(lower, [kernel(candidate, point) for point in points])
        mean = sum(a * b for a, b in zip(projected, weights, strict=True))
        deviation = sqrt(max(0., 1 - sum(value * value for value in projected)))
        return mean + 1.5 * deviation

    return sorted(candidates, key=acquisition, reverse=True)
