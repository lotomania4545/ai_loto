"""Bounded whole-ticket search with historical co-occurrence and shape effects."""
from collections import Counter
from itertools import combinations

from .mathematics import UNIVERSE
from .ticket_shapes import shape_effects, shape_key

PAIR_WINDOW = 64
PAIR_PRIOR_DRAWS = 64
PAIR_PRIOR = 30 / (43 * 42)
PAIR_ADJUSTMENT = (5 * 43) / (6 * 42)
SHORTLIST_SIZE = 14
TRIPLE_PRIOR_DRAWS = 128
TRIPLE_PRIOR = 120 / (43 * 42 * 41)
TRIPLE_ADJUSTMENT = 4 * 43 / (6 * 41)
SET_POLICIES = ("pair", "triple", "shape")


def pair_effects(history, shortlist):
    recent = history[-PAIR_WINDOW:]
    singles = Counter(n for draw in recent for n in draw)
    pairs = Counter(pair for draw in recent for pair in combinations(sorted(draw), 2))
    size = len(recent) + PAIR_PRIOR_DRAWS
    rates = {n: (singles[n] + PAIR_PRIOR_DRAWS * 6 / 43) / size for n in shortlist}
    return {(a, b): (pairs[a, b] + PAIR_PRIOR_DRAWS * PAIR_PRIOR) / size
            - PAIR_ADJUSTMENT * rates[a] * rates[b] for a, b in combinations(shortlist, 2)}


def triple_effects(history, shortlist):
    recent = history[-PAIR_WINDOW:]
    singles = Counter(n for draw in recent for n in draw)
    pairs = Counter(pair for draw in recent for pair in combinations(sorted(draw), 2))
    triples = Counter(triple for draw in recent for triple in combinations(sorted(draw), 3))
    size = len(recent) + TRIPLE_PRIOR_DRAWS
    rates = {n: (singles[n] + TRIPLE_PRIOR_DRAWS * 6 / 43) / size for n in shortlist}
    pair_rates = {(a, b): (pairs[a, b] + TRIPLE_PRIOR_DRAWS * PAIR_PRIOR) / size
                  for a, b in combinations(shortlist, 2)}
    return {
        (a, b, c): (triples[a, b, c] + TRIPLE_PRIOR_DRAWS * TRIPLE_PRIOR) / size
        - TRIPLE_ADJUSTMENT * (pair_rates[a, b] * rates[c] + pair_rates[a, c] * rates[b]
                               + pair_rates[b, c] * rates[a]) / 3
        for a, b, c in combinations(shortlist, 3)
    }


def optimize_tickets(scores, history, count, policy="pair"):
    if policy not in SET_POLICIES:
        raise ValueError("unsupported ticket set policy")
    shortlist = sorted(sorted(UNIVERSE, key=lambda n: (-scores[n - 1], n))[:SHORTLIST_SIZE])
    effects = pair_effects(history, shortlist)
    triples = triple_effects(history, shortlist) if policy == "triple" else None
    shapes = shape_effects(history[-PAIR_WINDOW:]) if policy == "shape" else None
    options = {}
    for ticket in combinations(shortlist, 6):
        # Joint utility is a ranking criterion, not a joint event probability.
        utility = sum(scores[n - 1] for n in ticket) + 4 * sum(
            effects[pair] for pair in combinations(ticket, 2))
        if triples is not None:
            utility += 8 * sum(triples[triple] for triple in combinations(ticket, 3))
        if shapes is not None:
            utility += 0.10 * shapes[shape_key(ticket)]
        options[ticket] = utility
    selected = []
    overlap = dict.fromkeys(options, 0)
    for _ in range(count):
        best = max(options, key=lambda ticket: options[ticket] - 0.02 * overlap[ticket])
        selected.append(best)
        del options[best]
        numbers = set(best)
        for ticket in options:
            overlap[ticket] = max(overlap[ticket], len(numbers.intersection(ticket)))
    return selected
