"""Candidate-wise temporal features on the 43-number universe."""
from collections import Counter
from itertools import combinations
from math import ceil, cos, dist, gcd, pi, sin
from random import Random

UNIVERSE = tuple(range(1, 44))
PRIMES = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41}
LAYOUTS = ("row", "column", "reverse", "snake", "zigzag", "spiral", "rotate", "mirror",
           "diagonal", "prime", "modulo", "sequence", "bit", "permutation")
DOMAINS = ("frequency", "recency", "gap", "trend", "number_theory", "sequence", "lattice",
           "geometry", "multidimensional", "graph", "signal", "nonlinear")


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
    if domain in ("lattice", "geometry", "multidimensional"):
        points = {n: p for p, n in lattice(width, layout, seed).items() if n is not None}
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
