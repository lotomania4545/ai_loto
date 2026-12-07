"""Chronological evaluation and explicit null models."""
from collections import Counter
from math import comb
from random import Random
from statistics import mean

from src.utils.helpers import calculate_hits

from .calibration import ProbabilityEvaluation, warm_up

NULL_MEAN = 36 / 43


def null_distribution():
    return [comb(6, k) * comb(37, 6 - k) / comb(43, 6) for k in range(7)]


def random_tickets(rng, count):
    tickets: dict[tuple[int, ...], None] = {}
    while len(tickets) < count:
        tickets[tuple(sorted(rng.sample(range(1, 44), 6)))] = None
    return list(tickets)


def payout(ticket, actual, bonus, prizes):
    hits = len(calculate_hits(ticket, actual))
    tier = {6: 1, 5: 2 if bonus in ticket else 3, 4: 4, 3: 5}.get(hits)
    return prizes.get(f"prize{tier}") if tier else 0


def match_results(tickets, draw):
    _, _, actual, bonus, prizes = draw
    return {"hits": [len(calculate_hits(t, actual)) for t in tickets],
            "payouts": [payout(t, actual, bonus, prizes) for t in tickets]}


def adjust(p_values):
    size = len(p_values)
    order = sorted(range(size), key=p_values.__getitem__)
    holm = [1.] * size
    fdr = [1.] * size
    bound = 0.
    for rank, i in enumerate(order):
        bound = max(bound, min(1., (size - rank) * p_values[i]))
        holm[i] = bound
    bound = 1.
    for rank in reversed(range(size)):
        i = order[rank]
        bound = min(bound, size * p_values[i] / (rank + 1))
        fdr[i] = bound
    return {"bonferroni": [min(1., size * p) for p in p_values], "holm": holm, "fdr_bh": fdr}


def validate_train_window(train_window):
    if train_window is not None and (type(train_window) is not int or not 8 <= train_window <= 260):
        raise ValueError("training window must be between 8 and 260 draws")


def walk_forward(model, draws, start, stop, seed, count=1, price=300, replicates=199, *,
                 calibration=True, train_window=None):
    validate_train_window(train_window)
    rng = Random(seed)
    hits = []
    draw_means = []
    revenues = []
    baseline = []
    baseline_revenues = []
    native_marginals = getattr(model, 'native_marginals', False)
    calibrator = (warm_up(model, draws, start, train_window=train_window)
                  if calibration and not native_marginals else None)
    probability_metrics = None
    if calibration:
        probability_metrics = (ProbabilityEvaluation(model.marginal_protocol) if native_marginals
                               else ProbabilityEvaluation())
    prefix = [row[2] for row in draws[:start]]
    for position in range(start, stop):
        draw = draws[position]
        training = prefix[-train_window:] if train_window is not None else prefix
        model.fit(training)
        scores = model.predict_scores()
        tickets = model.predict_candidates(count, scores=scores)
        if probability_metrics is not None and native_marginals:
            probability_metrics.add(scores, draw[2])
        if calibrator is not None and probability_metrics is not None:
            probability_metrics.add(calibrator.probabilities(scores), draw[2])
            calibrator.observe(scores, draw[2])
        result = match_results(tickets, draw)
        hits.extend(result["hits"])
        draw_means.append(mean(result["hits"]))
        revenues.extend(result["payouts"])
        control = match_results(random_tickets(rng, count), draw)
        baseline.extend(control["hits"])
        baseline_revenues.extend(control["payouts"])
        prefix.append(draw[2])
    if not hits:
        raise ValueError("empty evaluation period")
    histogram = Counter(hits)
    observed = mean(hits)
    simulated = []
    boot = []
    pairs = range(len(draw_means))
    for _ in range(replicates):
        null_rng = Random(rng.getrandbits(64))
        simulated.append(mean(
            len(set(ticket).intersection(draws[i][2]))
            for i in range(start, stop) for ticket in random_tickets(null_rng, count)))
        boot.append(mean(draw_means[rng.choice(pairs)] for _ in pairs))
    boot.sort()
    half = max(1, len(draw_means) // 2)
    periods = [mean(draw_means[:half]), mean(draw_means[half:] or draw_means[:half])]
    balance = peak = max_drawdown = 0
    if None not in revenues:
        for i in range(0, len(revenues), count):
            balance += sum(revenues[i:i + count]) - count * price
            peak = max(peak, balance)
            max_drawdown = max(max_drawdown, peak - balance)
    metrics = {
        "start_round": draws[start][0], "end_round": draws[stop - 1][0],
        "draws": stop - start, "tickets_per_draw": count, "ticket_price_yen": price,
        "mean": observed, "top_6_recall": observed / 6,
        "probability_metrics": probability_metrics.summary() if probability_metrics else None,
        "distribution": [histogram[k] for k in range(7)],
        "rates": {str(k): sum(histogram[j] for j in range(k, 7)) / len(hits)
                  for k in range(3, 7)},
        "baseline_mean": mean(baseline), "null_mean": NULL_MEAN,
        "null_distribution": null_distribution(), "excess": observed - NULL_MEAN,
        "p_mc_unadjusted": (1 + sum(value >= observed for value in simulated)) / (replicates + 1),
        "bootstrap_ci": [boot[int(0.025 * replicates)], boot[int(0.975 * replicates)]],
        "period_means": periods, "stability": abs(periods[0] - periods[1]),
        "return_ratio": sum(revenues) / (len(revenues) * price) if None not in revenues else None,
        "baseline_return_ratio": (sum(baseline_revenues) / (len(revenues) * price)
                                  if None not in baseline_revenues else None),
        "max_drawdown_yen": max_drawdown if None not in revenues else None,
    }
    if train_window is not None:
        metrics["train_window"] = train_window
    return metrics
