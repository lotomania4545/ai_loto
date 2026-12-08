"""Reproducible parallel annealing and discrete differential evolution."""
from math import exp
from random import Random

from .search_spaces import PARAMETERS, SHAPES, SPATIAL, domains_for, grid_size

ADAPTIVE_STRATEGIES = ("anneal", "differential")


def grid_vector(index, domain):
    domains = domains_for(domain)
    base = len(PARAMETERS) * len(domains)
    if index < base:
        parameter, family = divmod(index, len(domains))
        return family, parameter, 0
    spatial = tuple(name for name in domains if name in SPATIAL)
    slot, family = divmod(index - base, len(spatial))
    shape, parameter = divmod(slot, len(PARAMETERS))
    return domains.index(spatial[family]), parameter, shape + 1


def grid_index(vector, domain):
    domains = domains_for(domain)
    family, parameter, shape = vector
    family %= len(domains)
    parameter %= len(PARAMETERS)
    shape %= 1 + len(SHAPES)
    name = domains[family]
    if not shape or name not in SPATIAL:
        return parameter * len(domains) + family
    spatial = tuple(item for item in domains if item in SPATIAL)
    return (len(PARAMETERS) * len(domains)
            + ((shape - 1) * len(PARAMETERS) + parameter) * len(spatial) + spatial.index(name))


def accept(strategy, old, new, generation, rng):
    if new >= old:
        return True
    temperature = max(0.02, 0.35 / (1 + generation / 8))
    return strategy == "anneal" and rng.random() < exp((new - old) / temperature)


def neighbor(strategy, incumbents, slot, domain, rng):
    current = grid_vector(incumbents[slot][0], domain)
    genes = list(current)
    if strategy == "anneal":
        dimensions = [1]
        domains = domains_for(domain)
        if len(domains) > 1:
            dimensions.append(0)
        if domains[current[0]] in SPATIAL:
            dimensions.append(2)
        gene = rng.choice(dimensions)
        genes[gene] += rng.choice((-1, 1))
    else:
        a, b, c = (grid_vector(incumbents[i][0], domain)
                   for i in rng.sample([i for i in range(len(incumbents)) if i != slot], 3))
        forced = rng.randrange(3)
        for i in range(3):
            if i == forced or rng.random() < 0.75:
                genes[i] = round(a[i] + 0.7 * (b[i] - c[i]))
    return grid_index(genes, domain)


def cohort(strategy, seed, boundary, width, domain, previous, scores, seen):
    """Persist population selection and proposed grid indexes at each boundary."""
    rng = Random(f"{strategy}:{seed}:{boundary}:{domain}")
    total = grid_size(domain)
    incumbents: list[list] = []
    if previous:
        generation = boundary // width
        for lane, (proposal, score) in enumerate(zip(previous["proposals"], scores, strict=True)):
            current = previous["incumbents"][lane] if previous["incumbents"] else None
            kept = current if current and not accept(strategy, current[1], score, generation, rng) else [proposal, score]
            incumbents.append(kept)

    # Sampling at most len(seen) + width indexes guarantees a fallback for each
    # lane, even when no local proposal remains near the end of the grid.
    seen = set(seen)
    available = (i for i in rng.sample(range(total), min(total, len(seen) + width)) if i not in seen)
    proposals = []
    for slot in range(min(width, total - len(seen))):
        index: int | None = None
        if incumbents:
            for _ in range(8):
                proposal = neighbor(strategy, incumbents, slot, domain, rng)
                if proposal not in seen:
                    index = proposal
                    break
        if index is None:
            index = next(available)
        proposals.append(index)
        seen.add(index)
    return {"incumbents": incumbents, "proposals": proposals}
