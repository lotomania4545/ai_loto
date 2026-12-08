from contextlib import closing
from datetime import date
from random import Random

import pytest

from src.evo_loto.adaptive_search import mcts_plan
from src.evo_loto.multiobjective import select
from src.evo_loto.research import run
from src.evo_loto.storage import connect
from tests.test_prospective_research import load_draws
from tests.test_research_resume import evaluated_rows


def test_mcts_propagates_rewards_along_paths_and_exhausts_grid():
    initial = mcts_plan("frequency", 8, None, [], set(), Random(97))
    second = mcts_plan("frequency", 8, initial, [6] * 8, set(initial["proposals"]), Random(99))
    seen = set(initial["proposals"] + second["proposals"])
    final = mcts_plan("frequency", 8, second, [0] * 8, seen, Random(21))
    nodes = {tuple(path): (count, reward) for path, count, reward in final["nodes"]}
    assert nodes[()] == nodes[(0,)] == nodes[(0, 0)] == (16, 8)
    assert sum(count for path, (count, _) in nodes.items() if len(path) == 3) == 16
    assert len(seen | set(final["proposals"])) == 18


def entry(identifier, average, rare, stability, complexity):
    return ({"hypothesis_id": identifier, "complexity": complexity, "estimated_cost": 10},
            {"mean": average, "rates": {"5": rare}, "stability": stability}, 1.)


def test_pareto_selection_keeps_tradeoffs_and_discards_dominated_points():
    efficient = entry("efficient", 0.8, 0., 0.1, 1)
    high_hits = entry("high_hits", 1.2, 0.1, 0.3, 4)
    dominated = entry("dominated", 0.7, 0., 0.2, 2)
    entries = [dominated, high_hits, efficient]
    front = select(entries, len(entries), first_front_only=True)
    assert front == [efficient, high_hits]
    assert select(list(reversed(entries)), 3) == [efficient, high_hits, dominated]


@pytest.mark.parametrize("strategy", ["mcts", "pareto"])
def test_search_resumes_inside_a_generation(strategy):
    with closing(connect(":memory:")) as whole, closing(connect(":memory:")) as split:
        for db in (whole, split):
            load_draws(db, date(2026, 1, 1))
        options = {"seed": 17, "domain": "frequency", "strategy": strategy}
        run(whole, budget=16, workers=2, **options)
        run(split, budget=11, **options)
        run(split, budget=5, workers=3, **options)
        assert evaluated_rows(whole) == evaluated_rows(split)
        if strategy == "pareto":
            assert any(row[1]["parent_hypothesis_ids"] for row in evaluated_rows(whole)[8:])
        else:
            result = run(split, budget=4, **options)
            assert result["cursor"] == 18
            assert result["stop"] == "space_exhausted"
            assert split.execute("SELECT COUNT(*) FROM optimizer_cohorts "
                                 "WHERE json_type(payload,'$.nodes') IS NOT NULL").fetchone() == (1,)
