"""Deterministic Pareto selection with NSGA-II crowding distances."""


def objectives(entry):
    spec, metrics, _ = entry
    return (metrics["mean"], metrics["rates"]["5"], -metrics["stability"],
            -spec["complexity"], -spec["estimated_cost"])


def dominates(left, right):
    pairs = tuple(zip(left, right, strict=True))
    return all(a >= b for a, b in pairs) and any(a > b for a, b in pairs)


def front_indices(values, remaining):
    return [i for i in remaining if not any(dominates(values[j], values[i])
                                            for j in remaining if j != i)]


def crowding(values, front, identifiers):
    distances = dict.fromkeys(front, 0.)
    for dimension in range(len(values[front[0]])):
        ordered = sorted(front, key=lambda i: (values[i][dimension], identifiers[i]))
        low = values[ordered[0]][dimension]
        high = values[ordered[-1]][dimension]
        if high == low:
            continue
        distances[ordered[0]] = distances[ordered[-1]] = float("inf")
        for position in range(1, len(ordered) - 1):
            before = values[ordered[position - 1]][dimension]
            after = values[ordered[position + 1]][dimension]
            distances[ordered[position]] += (after - before) / (high - low)
    return sorted(front, key=lambda i: (-distances[i], identifiers[i]))


def select(entries, limit, *, first_front_only=False):
    values = [objectives(entry) for entry in entries]
    identifiers = [entry[0]["hypothesis_id"] for entry in entries]
    remaining = set(range(len(entries)))
    selected: list[int] = []
    while remaining and len(selected) < limit:
        front = front_indices(values, remaining)
        selected.extend(crowding(values, front, identifiers))
        if first_front_only:
            break
        remaining.difference_update(front)
    return [entries[i] for i in selected[:limit]]
