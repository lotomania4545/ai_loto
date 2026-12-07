"""Bounded whole-ticket search with shrunk historical pair effects."""
from collections import Counter
from itertools import combinations

from .mathematics import UNIVERSE

PAIR_WINDOW = 64
PAIR_PRIOR_DRAWS = 64
PAIR_PRIOR = 30 / (43 * 42)
PAIR_ADJUSTMENT = (5 * 43) / (6 * 42)
SHORTLIST_SIZE = 14


def pair_effects(history, shortlist):
    recent = history[-PAIR_WINDOW:]
    singles = Counter(n for draw in recent for n in draw)
    pairs = Counter(pair for draw in recent for pair in combinations(sorted(draw), 2))
    size = len(recent) + PAIR_PRIOR_DRAWS
    rates = {n: (singles[n] + PAIR_PRIOR_DRAWS * 6 / 43) / size for n in shortlist}
    return {(a, b): (pairs[a, b] + PAIR_PRIOR_DRAWS * PAIR_PRIOR) / size
            - PAIR_ADJUSTMENT * rates[a] * rates[b] for a, b in combinations(shortlist, 2)}


def optimize_tickets(scores, history, count):
    shortlist = sorted(sorted(UNIVERSE, key=lambda n: (-scores[n - 1], n))[:SHORTLIST_SIZE])
    effects = pair_effects(history, shortlist)
    options = {}
    for ticket in combinations(shortlist, 6):
        # Joint utility is a ranking criterion, not a joint event probability.
        options[ticket] = sum(scores[n - 1] for n in ticket) + 4 * sum(
            effects[pair] for pair in combinations(ticket, 2))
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
