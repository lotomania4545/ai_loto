"""Bounded symbolic models and deterministic, coverage-aware hypothesis generation."""
from collections.abc import Callable
from dataclasses import asdict, dataclass
from itertools import combinations
from math import cos, isfinite, log1p, sin, sqrt
from operator import add, mul, sub
from random import Random

from .learning import LEARNER_COMPLEXITY, LEARNERS, predict_learned
from .mathematics import DOMAINS, LAYOUTS, UNIVERSE, features
from .storage import digest

UNARY: dict[str, Callable[..., float]] = {"abs": abs, "sqrt": lambda x: sqrt(abs(x)), "log": lambda x: log1p(abs(x)),
         "sin": sin, "cos": cos}
BINARY: dict[str, Callable[..., float]] = {"add": add, "sub": sub, "mul": mul, "div": lambda x, y: x / y if abs(y) > 1e-9 else x,
          "mod": lambda x, y: x % y if abs(y) > 1e-9 else x, "min": min, "max": max,
          "gt": lambda x, y: float(x > y)}
COMMUTATIVE = {"add", "mul", "min", "max"}


def normalize(node, depth=0):
    if depth > 5:
        raise ValueError("AST exceeds maximum depth")
    if type(node) in (int, float):
        if not -10 <= node <= 10:
            raise ValueError("AST constant outside range")
        return float(node)
    if isinstance(node, str) and node in {"x", "y"}:
        return node
    if not isinstance(node, (tuple, list)) or not node or not isinstance(node[0], str):
        raise ValueError("invalid AST node")
    op, *args = node
    arity = 1 if op in UNARY else 2 if op in BINARY else 3 if op == "if" else 0
    if not arity or len(args) != arity:
        raise ValueError("unsupported AST operator or arity")
    args = [normalize(arg, depth + 1) for arg in args]
    if op in COMMUTATIVE:
        args.sort(key=repr)
    return (op, *args)


def calculate(node, x, y):
    if node == "x":
        return x
    if node == "y":
        return y
    if isinstance(node, float):
        return node
    op, *args = node
    if op == "if":
        return calculate(args[1 if calculate(args[0], x, y) > 0 else 2], x, y)
    values = [calculate(arg, x, y) for arg in args]
    result = (UNARY if op in UNARY else BINARY)[op](*values)
    return max(-1e6, min(1e6, result)) if isfinite(result) else 0.


def node_count(node):
    return 1 + sum(map(node_count, node[1:])) if isinstance(node, tuple) else 1


@dataclass(frozen=True)
class Hypothesis:
    mathematical_domain: str
    feature_definition: str
    representation: str
    width: int
    window: int
    temporal_lags: tuple[int, int]
    formula_ast: object
    random_seed: int
    generation: int = 0
    parent_hypothesis_ids: tuple[str, ...] = ()
    schema_version: int = 1
    prediction_method: str = "rank-and-diversify"
    status: str = "generated"
    created_at: str = ""

    def __post_init__(self):
        if (self.mathematical_domain not in DOMAINS or self.feature_definition not in DOMAINS
                or self.representation not in LAYOUTS or self.schema_version != 1
                or self.prediction_method not in ("rank-and-diversify", *LEARNERS)):
            raise ValueError("invalid hypothesis metadata")
        if (type(self.width) is not int or not 2 <= self.width <= 22
                or type(self.window) is not int or not 4 <= self.window <= 260
                or type(self.random_seed) is not int or not 0 <= self.random_seed < 2**32
                or type(self.generation) is not int or self.generation < 0):
            raise ValueError("invalid hypothesis parameter")
        if len(self.temporal_lags) != 2 or any(type(lag) is not int or not 1 <= lag <= 32
                                                for lag in self.temporal_lags):
            raise ValueError("invalid temporal lag")
        if len(self.parent_hypothesis_ids) > 2 or any(
            not isinstance(parent, str) or len(parent) != 64 for parent in self.parent_hypothesis_ids
        ):
            raise ValueError("invalid lineage")
        object.__setattr__(self, "formula_ast", normalize(self.formula_ast))
        object.__setattr__(self, "temporal_lags", tuple(self.temporal_lags))
        object.__setattr__(self, "parent_hypothesis_ids", tuple(self.parent_hypothesis_ids))

    @property
    def hypothesis_id(self):
        data = asdict(self)
        for key in ("generation", "parent_hypothesis_ids", "status", "created_at"):
            del data[key]
        if self.representation != "permutation":
            del data["random_seed"]
        return digest(data)


class Model:
    def __init__(self, spec):
        self.spec = spec

    def fit(self, history):
        self.history = tuple(history)
        return self

    def predict_scores(self):
        spec = self.spec
        if spec.prediction_method in LEARNERS:
            return predict_learned(spec.prediction_method, self.history, min(spec.window, 64),
                                   spec.temporal_lags[0])
        arguments = (spec.width, spec.representation, spec.random_seed)
        x = features(spec.mathematical_domain, self.history, spec.window,
                     spec.temporal_lags[0], *arguments)
        y = features(spec.feature_definition, self.history, spec.window,
                     spec.temporal_lags[1], *arguments)
        return [calculate(spec.formula_ast, a, b) for a, b in zip(x, y, strict=True)]

    def predict_candidates(self, count=1, *, scores=None):
        if scores is None:
            scores = self.predict_scores()
        previous = None
        if self.spec.mathematical_domain == "graph":
            previous = set(self.history[-1]) if self.history else set()
        return rank_tickets(scores, count, previous)

    def get_parameters(self):
        return asdict(self.spec)

    def get_complexity(self):
        if self.spec.prediction_method in LEARNERS:
            return LEARNER_COMPLEXITY[self.spec.prediction_method]
        return node_count(self.spec.formula_ast)

    def serialize(self):
        return {**self.get_parameters(), "hypothesis_id": self.spec.hypothesis_id,
                "complexity": self.get_complexity(), "estimated_cost": self.spec.window}

    @classmethod
    def deserialize(cls, payload):
        parameters = dict(payload)
        expected = parameters.pop("hypothesis_id", None)
        parameters.pop("complexity", None)
        parameters.pop("estimated_cost", None)
        spec = Hypothesis(**parameters)
        if expected is not None and spec.hypothesis_id != expected:
            raise ValueError("hypothesis checksum mismatch")
        return cls(spec)


def rank_tickets(scores, count, previous=None):
    ranking = sorted(UNIVERSE, key=lambda n: (-scores[n - 1], n))
    pool = ranking[:10]

    def score(ticket):
        pair_bonus = (sum(a in previous and b in previous for a, b in combinations(ticket, 2))
                      if previous else 0)
        return sum(scores[n - 1] for n in ticket) + pair_bonus * 0.02

    options = sorted((tuple(sorted(t)) for t in combinations(pool, 6)),
                     key=lambda t: (-score(t), t)) if count > 1 else []
    if count == 1 and previous is None:
        return [tuple(sorted(ranking[:6]))]
    if not options:
        return [max((tuple(sorted(t)) for t in combinations(pool, 6)), key=score)]
    selected = [options.pop(0)]
    while len(selected) < count:
        ticket = max(options, key=lambda t: score(t) - 0.15 * max(
            len(set(t).intersection(other)) for other in selected))
        options.remove(ticket)
        selected.append(ticket)
    return selected


def generate(seed, index, domain="all", parents=(), created_at="", *, catalog=DOMAINS):
    rng = Random(f"{seed}:{index}:{domain}")
    selected = catalog[index % len(catalog)] if domain == "all" else domain
    partner = rng.choice(catalog)
    left, right = (parents[index % len(parents)], parents[(index + 1) % len(parents)]) if parents else (
        None, None)
    gene = rng.choice(tuple(BINARY))
    base = left.formula_ast if left and node_count(left.formula_ast) <= 7 else "x"
    formula = "x" if index < len(catalog) and not parents else (
        gene, base, rng.choice(("y", "x", rng.randrange(-4, 5))))
    return Hypothesis(
        selected, right.mathematical_domain if right else partner,
        LAYOUTS[(index // 21) % len(LAYOUTS)], 2 + index % 21,
        rng.choice((8, 13, 26, 52, 104)), (rng.randint(1, 4), rng.randint(1, 8)),
        formula, rng.randrange(2**32),
        generation=1 + max(p.generation for p in parents) if parents else 0,
        parent_hypothesis_ids=tuple(dict.fromkeys(p.hypothesis_id for p in (left, right) if p)),
        created_at=created_at,
    )
