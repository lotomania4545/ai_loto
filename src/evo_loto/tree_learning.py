"""Bounded regression trees, draw-block bagging and logistic gradient boosting."""
from dataclasses import dataclass
from math import exp, log
from random import Random

from .mathematics import UNIVERSE

TREE_LEARNERS = ("random-forest", "gradient-boosting")
FOREST_SIZE = 4
FOREST_DEPTH = 2
BOOST_ROUNDS = 6
MIN_LEAF_ROWS = 16
BOOST_RATE = 0.8


@dataclass(frozen=True)
class Tree:
    value: float
    feature: int = 0
    threshold: float = 0.
    left: "Tree | None" = None
    right: "Tree | None" = None

    def score(self, row):
        if self.left is None or self.right is None:
            return self.value
        return (self.left if row[self.feature] <= self.threshold else self.right).score(row)


def best_split(rows, targets, features):
    best = None
    best_gain = 0.
    total = sum(targets)
    size = len(rows)
    for feature in features:
        bins: dict[float, tuple[int, float]] = {}
        for row, label in zip(rows, targets, strict=True):
            cut = row[feature]
            count, subtotal = bins.get(cut, (0, 0.))
            bins[cut] = count + 1, subtotal + label
        left_count = 0
        left_total = 0.
        for cut, (count, subtotal) in sorted(bins.items())[:-1]:
            left_count += count
            left_total += subtotal
            right_count = size - left_count
            if min(left_count, right_count) < MIN_LEAF_ROWS:
                continue
            right_total = total - left_total
            gain = left_total ** 2 / left_count + right_total ** 2 / right_count - total ** 2 / size
            if gain > best_gain + 1e-12:
                best_gain = gain
                best = feature, cut
    return best


def fit_tree(rows, targets, depth, rng=None):
    value = sum(targets) / len(targets)
    if depth == 0 or len(rows) < 2 * MIN_LEAF_ROWS:
        return Tree(value)
    columns = (1, 2, 3)
    features = sorted(rng.sample(columns, 2)) if rng else columns
    split = best_split(rows, targets, features)
    if split is None:
        return Tree(value)

    feature, threshold = split
    lhs, rhs, left_labels, right_labels = [], [], [], []
    for row, label in zip(rows, targets, strict=True):
        if row[feature] <= threshold:
            lhs.append(row)
            left_labels.append(label)
        else:
            rhs.append(row)
            right_labels.append(label)
    return Tree(value, feature, threshold, fit_tree(lhs, left_labels, depth - 1, rng),
                fit_tree(rhs, right_labels, depth - 1, rng))


def random_forest(rows, targets, forecast):
    draws = len(rows) // len(UNIVERSE)
    rng = Random(0)
    trees = []
    for _ in range(FOREST_SIZE):
        # A bootstrap unit is a draw, preserving its six positive labels and 37 negatives.
        indices: list[int] = []
        for _ in range(draws):
            start = len(UNIVERSE) * rng.randrange(draws)
            indices.extend(range(start, start + len(UNIVERSE)))
        trees.append(fit_tree([rows[i] for i in indices], [targets[i] for i in indices],
                              FOREST_DEPTH, rng))
    return [sum(tree.score(row) for tree in trees) / len(trees) for row in forecast]


def gradient_boosting(rows, targets, forecast):
    prior = log(6 / 37)
    predictions = [prior] * len(rows)
    trees = []
    for _ in range(BOOST_ROUNDS):
        residuals = [label - 1 / (1 + exp(-score))
                     for label, score in zip(targets, predictions, strict=True)]
        tree = fit_tree(rows, residuals, depth=1)
        trees.append(tree)
        predictions = [score + BOOST_RATE * tree.score(row)
                       for row, score in zip(rows, predictions, strict=True)]
    return [prior + BOOST_RATE * sum(tree.score(row) for tree in trees) for row in forecast]


TREE_COMPLEXITY = {"random-forest": FOREST_SIZE * 2 ** FOREST_DEPTH,
                   "gradient-boosting": BOOST_ROUNDS * 2}
