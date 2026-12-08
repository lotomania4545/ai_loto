"""Reproducible population and bandit search on the finite grid."""
from math import exp, log, sqrt
from random import Random

from .search_spaces import PARAMETERS, SHAPES, SPATIAL, domains_for, grid_size

ADAPTIVE_STRATEGIES = ("anneal", "differential", "particle", "bandit", "mcts")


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


def particle_step(position, personal, global_best, velocity, domain, rng):
    spans = (len(domains_for(domain)), len(PARAMETERS), 1 + len(SHAPES))
    vectors = [grid_vector(index, domain) for index in (position, personal, global_best)]
    current, own, best = vectors
    speeds = []
    for x, p, g, v, span in zip(current, own, best, velocity, spans, strict=True):
        limit = (span - 1) / 2
        speed = 0.55 * v + 1.3 * rng.random() * (p - x) + 1.3 * rng.random() * (g - x)
        speeds.append(max(-limit, min(limit, speed)))
    index = grid_index([round(x + speed) for x, speed in zip(current, speeds, strict=True)], domain)
    return index, speeds


def bandit_plan(domain, width, previous, scores, seen, rng):
    families = domains_for(domain)
    stats = [entry[:] for entry in previous["arms"]] if previous else [[0, 0.] for _ in families]
    if previous:
        for index, score in zip(previous["proposals"], scores, strict=True):
            arm = grid_vector(index, domain)[0]
            stats[arm][0] += 1
            stats[arm][1] += score / 6

    remaining: list[list[int]] = [[] for _ in families]
    for index in range(grid_size(domain)):
        if index not in seen:
            remaining[grid_vector(index, domain)[0]].append(index)
    reservations = [0] * len(families)
    proposals: list[int] = []
    for _ in range(min(width, sum(map(len, remaining)))):
        total = 1 + sum(count for count, _ in stats) + len(proposals)

        def upper_bound(arm):
            count, reward = stats[arm]
            allocated = count + reservations[arm]
            if not allocated:
                return float("inf")
            return (reward / count if count else 0.) + sqrt(2 * log(total) / allocated)

        arm = max((i for i, queue in enumerate(remaining) if queue), key=upper_bound)
        index = rng.randrange(len(remaining[arm]))
        proposals.append(remaining[arm].pop(index))
        reservations[arm] += 1
    return {"arms": stats, "proposals": proposals}


def mcts_plan(domain, width, previous, scores, seen, rng):
    """Batched UCT with random rollout and updates from evaluated leaves."""
    def path_for(index):
        family, parameter, shape = grid_vector(index, domain)
        return family, shape, parameter

    stats = {tuple(path): [count, reward] for path, count, reward in previous["nodes"]} if previous else {}
    if previous:
        for index, score in zip(previous["proposals"], scores, strict=True):
            path = path_for(index)
            for depth in range(len(path) + 1):
                node = stats.setdefault(path[:depth], [0, 0.])
                node[0] += 1
                node[1] += score / 6

    branches: dict[tuple, set[int]] = {}
    leaves = {}
    for index in range(grid_size(domain)):
        if index in seen:
            continue
        path = path_for(index)
        leaves[path] = index
        for depth, gene in enumerate(path):
            branches.setdefault(path[:depth], set()).add(gene)

    reservations: dict[tuple, int] = {}
    proposals = []
    for _ in range(min(width, len(leaves))):
        path = ()
        rollout = False
        reservations[path] = reservations.get(path, 0) + 1
        while path in branches:
            children = [(*path, gene) for gene in sorted(branches[path])]
            unvisited = [node for node in children if node not in stats and node not in reservations]
            if rollout or unvisited:
                path = rng.choice(children if rollout else unvisited)
                rollout = True
            else:
                total = 1 + stats.get(path, [0, 0.])[0] + reservations[path]

                def uct(node):
                    count, reward = stats.get(node, [0, 0.])
                    return (reward / count if count else 0.) + sqrt(
                        2 * log(total) / (count + reservations.get(node, 0)))

                path = max(children, key=uct)
            reservations[path] = reservations.get(path, 0) + 1

        proposals.append(leaves[path])
        for depth in reversed(range(len(path))):
            parent = path[:depth]
            branches[parent].remove(path[depth])
            if branches[parent]:
                break
            del branches[parent]
    return {"nodes": [[list(path), *stats[path]] for path in sorted(stats)], "proposals": proposals}


def cohort(strategy, seed, boundary, width, domain, previous, scores, seen):
    """Persist population selection and proposed grid indexes at each boundary."""
    rng = Random(f"{strategy}:{seed}:{boundary}:{domain}")
    if strategy == "mcts":
        return mcts_plan(domain, width, previous, scores, seen, rng)
    if strategy == "bandit":
        return bandit_plan(domain, width, previous, scores, seen, rng)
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
    proposals: list[int] = []
    velocities = []
    for slot in range(min(width, total - len(seen))):
        index: int | None = None
        if incumbents and strategy == "particle":
            best = max(incumbents, key=lambda entry: entry[1])[0]
            proposal, velocity = particle_step(previous["proposals"][slot], incumbents[slot][0],
                                               best, previous["velocities"][slot], domain, rng)
            if proposal not in seen:
                index = proposal
        elif incumbents:
            for _ in range(8):
                proposal = neighbor(strategy, incumbents, slot, domain, rng)
                if proposal not in seen:
                    index = proposal
                    break
        if strategy == "particle":
            velocities.append(velocity if index is not None else [0., 0., 0.])
        if index is None:
            index = next(available)
        proposals.append(index)
        seen.add(index)
    plan = {"incumbents": incumbents, "proposals": proposals}
    if strategy == "particle":
        plan["velocities"] = velocities
    return plan
