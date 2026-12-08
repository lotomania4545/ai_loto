"""Deterministic, cursor-addressable search strategies."""
from dataclasses import replace
from itertools import product
from random import Random

from .bayesian import order_candidates
from .learning import BASE_LEARNERS
from .tree_learning import TREE_LEARNERS
from .mathematics import DOMAINS, LAYOUTS
from .models import BINARY, Hypothesis, generate

STRATEGIES = ("coverage", "grid", "random", "beam", "bayesian", "ml", "tree", "anneal",
              "differential", "particle", "bandit", "mcts", "pareto")
WINDOWS = (8, 26, 104)
LAGS = (1, 2, 4)
FORMULAS = ("x", ("sub", 0, "x"))
PARAMETERS = tuple(product(WINDOWS, LAGS, FORMULAS))
TREE_PARAMETERS = tuple(product((8, 26, 64), LAGS, TREE_LEARNERS))
LEARNER_PARAMETERS = (*product((8, 26, 64), LAGS, BASE_LEARNERS), *TREE_PARAMETERS)
SPATIAL = ("lattice", "geometry", "multidimensional", "toroidal", "triangle")
SHAPES = tuple((width, layout) for width, layout in product(range(2, 23), LAYOUTS)
               if (width, layout) != (7, "row"))


def domains_for(domain, catalog=DOMAINS):
    return catalog if domain == "all" else (domain,)


def grid_size(domain, catalog=DOMAINS):
    return len(PARAMETERS) * sum(1 + (len(SHAPES) if name in SPATIAL else 0)
                                 for name in domains_for(domain, catalog))


def space_size(strategy, domain, catalog=DOMAINS):
    if strategy in ("ml", "tree"):
        if domain not in ("all", "frequency"):
            raise ValueError("ml and tree use the frequency and gap feature family")
        return len(TREE_PARAMETERS if strategy == "tree" else LEARNER_PARAMETERS)
    return grid_size(domain, catalog) if strategy in ("grid", "bayesian", "anneal", "differential", "particle", "bandit", "mcts") else None


def grid_candidate(seed, index, domain, created_at, *, catalog=DOMAINS):
    domains = domains_for(domain, catalog)
    base_size = len(PARAMETERS) * len(domains)
    if not 0 <= index < grid_size(domain, catalog):
        raise ValueError("grid cursor outside its parameter space")
    if index < base_size:
        parameter, position = divmod(index, len(domains))
        selected, width, layout = domains[position], 7, "row"
    else:
        spatial = tuple(name for name in domains if name in SPATIAL)
        slot, position = divmod(index - base_size, len(spatial))
        shape, parameter = divmod(slot, len(PARAMETERS))
        selected = spatial[position]
        width, layout = SHAPES[shape]
    window, lag, formula = PARAMETERS[parameter]
    return Hypothesis(selected, selected, layout, width, window, (lag, 1), formula, seed,
                      created_at=created_at)


def beam_candidate(seed, index, domain, parents, created_at):
    if not parents:
        return generate(seed, index, domain, created_at=created_at)
    parent = parents[index % len(parents)]
    rng = Random(f"beam:{seed}:{index}:{domain}")
    fields = {
        "window": rng.choice(tuple(window for window in WINDOWS if window != parent.window)),
        "temporal_lags": (parent.temporal_lags[0] % 8 + 1, parent.temporal_lags[1]),
        "formula_ast": rng.choice((("add", "x", "y"), ("sub", "x", "y"), ("mul", "x", "y"))),
    }
    if parent.mathematical_domain in SPATIAL:
        fields["width"] = 2 + (parent.width - 1) % 21
        fields["representation"] = LAYOUTS[(LAYOUTS.index(parent.representation) + 1) % len(LAYOUTS)]
    gene = rng.choice(tuple(fields))
    return replace(parent, **{gene: fields[gene]}, generation=parent.generation + 1,
                   parent_hypothesis_ids=(parent.hypothesis_id,), created_at=created_at)


def candidate(strategy, seed, index, domain, parents, created_at, *, catalog=DOMAINS):
    if strategy == "grid":
        return grid_candidate(seed, index, domain, created_at, catalog=catalog)
    if strategy in ("ml", "tree"):
        return ml_candidate(index, created_at, tree_only=strategy == "tree")
    if strategy in ("beam", "pareto"):
        return beam_candidate(seed, index, domain, parents, created_at)
    if strategy == "random":
        rng = Random(f"random:{seed}:{index}:{domain}")
        return Hypothesis(
            rng.choice(domains_for(domain, catalog)), rng.choice(catalog), rng.choice(LAYOUTS),
            rng.randrange(2, 23), rng.choice(WINDOWS), (rng.choice(LAGS), rng.choice(LAGS)),
            rng.choice((*FORMULAS, (rng.choice(tuple(BINARY)), "x", "y"))),
            rng.randrange(2**32), created_at=created_at,
        )
    if strategy == "coverage":
        return generate(seed, index, domain, parents, created_at, catalog=catalog)
    raise ValueError("unknown research strategy")


def ml_candidate(index, created_at, tree_only=False):
    window, lag, method = (TREE_PARAMETERS if tree_only else LEARNER_PARAMETERS)[index]
    return Hypothesis("frequency", "gap", "row", 7, window, (lag, 1), "x", 0,
                      prediction_method=method, created_at=created_at)


def bayesian_cohort(seed, boundary, domain, seen, observations, created_at):
    rng = Random(f"bayesian:{seed}:{boundary}:{domain}")
    size = grid_size(domain)
    # Enough slots to find up to 64 unseen models even near exhaustion.
    indexes = rng.sample(range(size), min(size, len(seen) + 64))
    pool = []
    for index in indexes:
        spec = grid_candidate(seed, index, domain, created_at)
        if spec.hypothesis_id not in seen:
            pool.append(spec)
            if len(pool) == 64:
                break
    return order_candidates(pool, observations)
