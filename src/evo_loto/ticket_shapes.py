"""Geometry of complete lottery tickets on a fixed seven-column grid."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import log
from random import Random

from .mathematics import UNIVERSE, lattice

POINTS = {n: point for point, n in lattice(7).items() if n is not None}
REFERENCE_DRAWS = 1024
PRIOR_DRAWS = 64
# A 7×7 grid bounds the doubled hull area at 72. Collinear counts are capped at 3.
SHAPE_BINS = 10 * 4


def orientation(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def half_hull(points):
    hull: list[tuple[int, int]] = []
    for point in points:
        while len(hull) >= 2 and orientation(hull[-2], hull[-1], point) <= 0:
            hull.pop()
        hull.append(point)
    return hull


@lru_cache(maxsize=8192)
def shape_key(ticket):
    points = sorted(POINTS[n] for n in ticket)
    hull = half_hull(points)[:-1] + half_hull(reversed(points))[:-1]
    area = abs(sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(hull, hull[1:] + hull[:1], strict=True)))
    aligned = sum(orientation(*triple) == 0 for triple in combinations(points, 3))
    return area // 8, min(3, aligned)


@lru_cache(maxsize=1)
def reference_counts():
    rng = Random("evo-loto-shape-reference-v1")
    return Counter(shape_key(tuple(sorted(rng.sample(UNIVERSE, 6)))) for _ in range(REFERENCE_DRAWS))


def shape_effects(history):
    observed = Counter(shape_key(tuple(sorted(draw))) for draw in history)
    reference = reference_counts()
    result = {}
    for area in range(10):
        for aligned in range(4):
            key = (area, aligned)
            prior = (reference[key] + 1) / (REFERENCE_DRAWS + SHAPE_BINS)
            posterior = (observed[key] + PRIOR_DRAWS * prior) / (len(history) + PRIOR_DRAWS)
            result[key] = max(-1., min(1., log(posterior / prior)))
    return result
