"""Candidate-wise temporal features on the 43-number universe."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import ceil, cos, dist, gcd, log, pi, sin, sqrt
from random import Random

UNIVERSE = tuple(range(1, 44))
PRIMES = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41}
LAYOUTS = ("row", "column", "reverse", "snake", "zigzag", "spiral", "rotate", "mirror",
           "diagonal", "prime", "modulo", "sequence", "bit", "permutation")
DOMAINS = ("frequency", "recency", "gap", "trend", "number_theory", "sequence", "lattice",
           "geometry", "multidimensional", "graph", "signal", "nonlinear",
           "transition", "hypergraph", "autocorrelation", "entropy", "toroidal", "triangle", "gap_survival", "haar_detail", "pagerank", "markov_transition", "dct_smooth", "change_point", "autoregression", "local_level", "hidden_markov")


def lattice(width, layout="row", seed=0):
    if not 2 <= width <= 22 or layout not in LAYOUTS:
        raise ValueError("unknown lattice layout or width")
    height = ceil(43 / width)
    cells = [(r, c) for r in range(height) for c in range(width)]
    numbers = list(UNIVERSE)
    if layout == "spiral":
        cells = []
        for layer in range(ceil(min(width, height) / 2)):
            top = left = layer
            bottom, right = height - 1 - layer, width - 1 - layer
            cells.extend((top, c) for c in range(left, right + 1))
            cells.extend((r, right) for r in range(top + 1, bottom + 1))
            if bottom > top:
                cells.extend((bottom, c) for c in range(right - 1, left - 1, -1))
            if right > left:
                cells.extend((r, left) for r in range(bottom - 1, top, -1))
    elif layout in ("column", "snake", "zigzag", "diagonal", "reverse"):
        keys = {
            "column": lambda p: (p[1], p[0]),
            "snake": lambda p: (p[0], p[1] * (-1 if p[0] % 2 else 1)),
            "zigzag": lambda p: (sum(p), p[0] * (-1 if sum(p) % 2 else 1)),
            "diagonal": lambda p: (sum(p), p[0]),
            "reverse": lambda p: (-p[0], -p[1]),
        }
        cells.sort(key=keys[layout])
    elif layout == "rotate":
        cells = [(c, height - 1 - r) for r, c in cells]
    elif layout == "mirror":
        cells = [(r, width - 1 - c) for r, c in cells]
    elif layout == "permutation":
        Random(seed).shuffle(numbers)
    else:
        keys = {"prime": lambda n: (n not in PRIMES, n), "modulo": lambda n: (n % 5, n),
                "sequence": lambda n: (n not in {1, 2, 3, 5, 8, 13, 21, 34}, n),
                "bit": lambda n: (n.bit_count(), n)}
        if layout in keys:
            numbers.sort(key=keys[layout])
    return dict(zip(cells, [*numbers, *([None] * (len(cells) - 43))], strict=True))


def features(domain, history, window, lag, width, layout, seed):
    end = len(history) - lag + 1
    recent = history[max(0, end - window):end] if end > 0 else []
    if not recent:
        return [0.] * 43
    last = recent[-1]
    counts = Counter(n for draw in recent for n in draw)
    if domain == "hidden_markov":
        return hidden_markov_scores(recent)
    if domain == "local_level":
        return local_level_scores(recent)
    if domain == "autoregression":
        return autoregression_scores(recent, counts)
    if domain == "change_point":
        return change_point_scores(recent, counts)
    if domain == "dct_smooth":
        scores = [0.] * len(UNIVERSE)
        for draw, weight in zip(recent, dct_endpoint_weights(len(recent)), strict=True):
            for number in draw:
                scores[number - 1] += weight
        return scores
    if domain == "markov_transition":
        return markov_transition_scores(recent)
    if domain == "pagerank":
        return pagerank_scores(recent)
    if domain == "gap_survival":
        return gap_survival_scores(recent)
    if domain == "haar_detail":
        half = len(recent) // 2
        if half == 0:
            return [0.] * len(UNIVERSE)
        older = Counter(n for draw in recent[-2 * half:-half] for n in draw)
        newer = Counter(n for draw in recent[-half:] for n in draw)
        scale = sqrt(2 * half)
        return [(newer[n] - older[n]) / scale for n in UNIVERSE]
    if domain == "frequency":
        return [counts[n] / len(recent) for n in UNIVERSE]
    if domain in ("recency", "gap", "trend", "signal"):
        weights = {
            "recency": lambda i: 0.9 ** i,
            "gap": lambda i: i / window,
            "trend": lambda i: 1 - 2 * i / window,
            "signal": lambda i: cos(2 * pi * i / max(2, window // 2)),
        }
        values: dict[int, float] = {}
        for i, draw in enumerate(reversed(recent)):
            for n in draw:
                weight = weights[domain](i)
                values[n] = values.get(n, 0.) + weight if domain != "gap" else values.get(n, weight)
        return [values.get(n, 1. if domain == "gap" else 0.) for n in UNIVERSE]
    if domain == "number_theory":
        return [sum(gcd(n, m) > 1 for m in last) / 6 for n in UNIVERSE]
    if domain == "sequence":
        return [sum(abs(n - m) in {1, 2, 3, 5, 8, 13, 21, 34} for m in last) / 6 for n in UNIVERSE]
    if domain in ("transition", "hypergraph", "autocorrelation", "entropy"):
        recent_sets = [set(draw) for draw in recent]
        if domain == "transition":
            transition_weights = [len(recent_sets[-1] & previous) for previous in recent_sets[:-1]]
            total = sum(transition_weights) + 1
            return [(6 / 43 + sum(weight for weight, result in zip(transition_weights, recent_sets[1:], strict=True)
                                  if n in result)) / total for n in UNIVERSE]
        if domain == "hypergraph":
            return [sum(len(draw.intersection(last)) ** 2 for draw in recent_sets if n in draw)
                    / (36 * len(recent)) for n in UNIVERSE]
        probabilities = [counts[n] / len(recent) for n in UNIVERSE]
        if domain == "entropy":
            return [-p * log(p) - (1 - p) * log(1 - p) if 0 < p < 1 else 0.
                    for p in probabilities]
        previous, following = recent_sets[:-1], recent_sets[1:]
        return [sum((int(n in a) - p) * (int(n in b) - p)
                    for a, b in zip(previous, following, strict=True)) / max(1, len(previous))
                for n, p in zip(UNIVERSE, probabilities, strict=True)]
    if domain in ("lattice", "geometry", "multidimensional", "toroidal", "triangle"):
        grid = lattice(width, layout, seed)
        points = {n: p for p, n in grid.items() if n is not None}
        if domain == "toroidal":
            rows = 1 + max(r for r, _ in grid)
            columns = 1 + max(c for _, c in grid)

            def periodic_distance(a, b):
                dr, dc = (abs(a[0] - b[0]), abs(a[1] - b[1]))
                return dist((0, 0), (min(dr, rows - dr), min(dc, columns - dc)))

            return [sum(1 / (1 + periodic_distance(points[n], points[m])) for m in last) / 6
                    for n in UNIVERSE]
        if domain == "triangle":
            return triangle_scores(points, last)
        if domain == "multidimensional":
            points = {n: (r, c, sin(n * pi / 43)) for n, (r, c) in points.items()}
        if domain == "lattice":
            return [sum(any(a == b for a, b in zip(points[n], points[m])) for m in last)
                    / 6 for n in UNIVERSE]
        center = tuple(sum(axis) / 6 for axis in zip(*(points[n] for n in last)))
        return [1 / (1 + dist(points[n], center)) for n in UNIVERSE]
    if domain == "graph":
        edges = Counter(pair for draw in recent for pair in combinations(sorted(draw), 2))
        return [sum(edges[tuple(sorted((n, m)))] for m in last if m != n) / window
                for n in UNIVERSE]
    if domain == "nonlinear":
        state = sum(last) / 258
        target = 43 * 3.9 * state * (1 - state)
        return [1 / (1 + abs(n - target)) for n in UNIVERSE]
    raise ValueError("unknown domain")


def triangle_scores(points, last):
    def double_area(a, b, c):
        return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    observed = sorted(double_area(*(points[n] for n in triple)) for triple in combinations(last, 3))
    typical = (observed[9] + observed[10]) / 2
    return [sum(1 / (1 + abs(double_area(points[n], points[a], points[b]) - typical))
                for a, b in combinations(last, 2) if n not in (a, b)) / 15 for n in UNIVERSE]



def gap_survival_scores(recent):
    positions: dict[int, list[int]] = {n: [] for n in UNIVERSE}
    for index, draw in enumerate(recent):
        for number in draw:
            positions[number].append(index)
    scores = []
    for number in UNIVERSE:
        observed = positions[number]
        age = len(recent) - 1 - observed[-1] if observed else len(recent)
        gaps = [right - left for left, right in zip(observed, observed[1:])]
        at_risk = sum(gap > age for gap in gaps)
        events = sum(gap == age + 1 for gap in gaps)
        scores.append((events + 6 / 43) / (at_risk + 1))
    return scores



def pagerank_scores(recent):
    """Personalized PageRank on the weighted main-number co-occurrence graph."""
    neighbors: list[Counter[int]] = [Counter() for _ in UNIVERSE]
    for draw in recent:
        for a, b in combinations(sorted(draw), 2):
            neighbors[a - 1][b - 1] += 1
            neighbors[b - 1][a - 1] += 1
    transitions = []
    for edges in neighbors:
        total = edges.total()
        transitions.append([(target, weight / total) for target, weight in edges.items()])
    last = set(recent[-1])
    restart = [1 / len(last) if n in last else 0. for n in UNIVERSE]
    scores = restart
    damping = 0.85
    for _ in range(64):
        dangling = sum(score for score, edges in zip(scores, transitions, strict=True) if not edges)
        next_scores = [(1 - damping + damping * dangling) * weight for weight in restart]
        for score, outgoing in zip(scores, transitions, strict=True):
            for target, weight in outgoing:
                next_scores[target] += damping * score * weight
        if sum(abs(a - b) for a, b in zip(scores, next_scores, strict=True)) < 1e-10:
            return next_scores
        scores = next_scores
    return scores



def markov_transition_scores(recent):
    """Apply the squared row-stochastic transition matrix to the last draw."""
    counts: list[Counter[int]] = [Counter() for _ in UNIVERSE]
    for previous, following in zip(recent[:-1], recent[1:], strict=True):
        for number in previous:
            counts[number - 1].update(following)
    uniform = 1 / len(UNIVERSE)
    matrix = []
    for row in counts:
        total = row.total() + 1
        matrix.append([(row[n] + uniform) / total for n in UNIVERSE])
    last = recent[-1]
    first_step = [sum(matrix[n - 1][j] for n in last) / len(last)
                  for j in range(len(UNIVERSE))]
    return [sum(probability * weight for probability, weight in zip(first_step, column, strict=True))
            for column in zip(*matrix, strict=True)]



@lru_cache(maxsize=128)
def dct_endpoint_weights(length):
    """Weights for the inverse DCT at the latest time using three low modes and DC."""
    modes = range(1, min(4, length))
    endpoint = [cos(pi * k * (length - 0.5) / length) for k in modes]
    return tuple(
        (1 + 2 * sum(coefficient * cos(pi * k * (index + 0.5) / length)
                     for k, coefficient in zip(modes, endpoint, strict=True))) / length
        for index in range(length)
    )



def change_point_scores(recent, totals):
    """Signed CUSUM at each number's strongest admissible split."""
    length = len(recent)
    prefix: Counter[int] = Counter()
    scores = [0.] * len(UNIVERSE)
    for left, draw in enumerate(recent, 1):
        prefix.update(draw)
        right = length - left
        if min(left, right) < 4:
            continue
        scale = sqrt(left * right / length)
        for index, number in enumerate(UNIVERSE):
            before = prefix[number] / left
            after = (totals[number] - prefix[number]) / right
            score = scale * (after - before)
            if abs(score) > abs(scores[index]):
                scores[index] = score
    return scores



def autoregression_scores(recent, totals):
    """Fit a binary-indicator AR(1) with an unpenalized intercept and ridge slope."""
    if len(recent) == 1:
        return [float(n in recent[0]) for n in UNIVERSE]
    first, last = set(recent[0]), set(recent[-1])
    overlaps: Counter[int] = Counter()
    previous = first
    for draw in recent[1:]:
        current = set(draw)
        overlaps.update(previous & current)
        previous = current
    pairs = len(recent) - 1
    scores = []
    for number in UNIVERSE:
        predictor_sum = totals[number] - int(number in last)
        response_sum = totals[number] - int(number in first)
        predictor_mean = predictor_sum / pairs
        covariance = overlaps[number] - predictor_mean * response_sum
        variance = predictor_sum * (1 - predictor_mean)
        slope = covariance / (variance + 1)
        score = response_sum / pairs + slope * (int(number in last) - predictor_mean)
        scores.append(score)
    return scores



def local_level_scores(recent):
    """Filter binary indicators with a scalar Gaussian local-level approximation."""
    base_rate = 6 / len(UNIVERSE)
    observation_variance = base_rate * (1 - base_rate)
    process_variance = observation_variance / 100
    variance = observation_variance
    scores = [base_rate] * len(UNIVERSE)
    for draw in recent:
        predicted_variance = variance + process_variance
        gain = predicted_variance / (predicted_variance + observation_variance)
        variance = (1 - gain) * predicted_variance
        observed = set(draw)
        scores = [score + gain * (int(number in observed) - score)
                  for number, score in zip(UNIVERSE, scores, strict=True)]
    return scores



def hidden_markov_scores(recent):
    """Filter symmetric low/high occurrence regimes and score the next observation."""
    base_rate = 6 / len(UNIVERSE)
    low_rate, high_rate = base_rate * 0.5, base_rate * 1.5
    switch = 0.05
    persistence = 1 - 2 * switch
    high_state = [0.5] * len(UNIVERSE)
    for draw in recent:
        observed = set(draw)
        for index, number in enumerate(UNIVERSE):
            prior = switch + persistence * high_state[index]
            if number in observed:
                high, low = high_rate, low_rate
            else:
                high, low = 1 - high_rate, 1 - low_rate
            high_state[index] = prior * high / (prior * high + (1 - prior) * low)
    return [low_rate + (high_rate - low_rate) * (switch + persistence * probability)
            for probability in high_state]
