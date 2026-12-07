"""Serializable rank-weighted ensembles of previously evaluated models."""
import json
from itertools import groupby

from .calibration import TRAINING_ROUNDS, RankCalibrator
from .mathematics import UNIVERSE
from .models import Model, rank_tickets
from .storage import canonical, digest
from .ticket_sets import SET_POLICIES, optimize_tickets

ENSEMBLE_METHOD = "rank-ensemble-v1"
PROBABILITY_METHOD = "probability-ensemble-v1"
ENSEMBLE_MODES = ("rank", "probability")
TICKET_POLICIES = ("rank", *SET_POLICIES)
MAX_MEMBERS = 5


def validate_size(size):
    if type(size) is not int or size not in (0, *range(2, MAX_MEMBERS + 1)):
        raise ValueError("ensemble requires 2 to 5 members (or 0 to disable)")


def validate_options(size, mode, ticket_policy):
    validate_size(size)
    if mode not in ENSEMBLE_MODES or ticket_policy not in TICKET_POLICIES:
        raise ValueError("unsupported ensemble mode or ticket policy")
    if not size and (mode != "rank" or ticket_policy != "rank"):
        raise ValueError("ensemble mode and ticket policy require ensemble members")


def rank_scores(scores):
    ordered = sorted(range(len(UNIVERSE)), key=lambda index: -scores[index])
    result = [0.] * len(UNIVERSE)
    offset = 0
    for _, group in groupby(ordered, key=scores.__getitem__):
        indices = tuple(group)
        average_rank = offset + (len(indices) - 1) / 2
        for index in indices:
            result[index] = 1 - average_rank / (len(UNIVERSE) - 1)
        offset += len(indices)
    return result


class Ensemble:
    def __init__(self, payloads, mode="rank", ticket_policy="rank"):
        if not isinstance(payloads, (tuple, list)) or len(payloads) < 2:
            raise ValueError("ensemble requires at least two member models")
        validate_options(len(payloads), mode, ticket_policy)
        self.mode = mode
        self.ticket_policy = ticket_policy
        self.native_marginals = mode == "probability"
        self.marginal_protocol = PROBABILITY_METHOD
        self.history: tuple = ()
        self.calibrators: tuple[RankCalibrator, ...] = ()
        self.cached_member_scores: list = []
        self.members = tuple(Model.deserialize(payload) for payload in payloads)
        self.member_ids = tuple(model.spec.hypothesis_id for model in self.members)
        if len(set(self.member_ids)) != len(self.members):
            raise ValueError("ensemble members must be distinct")
        weights = [1 / (rank + 1) for rank in range(len(self.members))]
        self.weights = tuple(weight / sum(weights) for weight in weights)

    def fit(self, history):
        prefix = tuple(history)
        if self.native_marginals:
            self.fit_marginals(prefix)
        else:
            for model in self.members:
                model.fit(prefix)
        self.history = prefix
        return self

    def fit_marginals(self, prefix):
        if self.calibrators and prefix == self.history:
            return
        if self.calibrators and len(prefix) == len(self.history) + 1 and prefix[:-1] == self.history:
            for calibrator, scores in zip(self.calibrators, self.cached_member_scores, strict=True):
                calibrator.observe(scores, prefix[-1])
        else:
            self.calibrators = tuple(RankCalibrator() for _ in self.members)
            for end in range(max(0, len(prefix) - TRAINING_ROUNDS), len(prefix)):
                for model, calibrator in zip(self.members, self.calibrators, strict=True):
                    scores = model.fit(prefix[:end]).predict_scores()
                    calibrator.observe(scores, prefix[end])
        self.cached_member_scores = [model.fit(prefix).predict_scores() for model in self.members]

    @property
    def marginal_training_rounds(self):
        return self.calibrators[0].training_rounds if self.calibrators else 0

    def predict_scores(self):
        if self.native_marginals:
            inputs = [calibrator.probabilities(scores) for calibrator, scores in
                      zip(self.calibrators, self.cached_member_scores, strict=True)]
        else:
            inputs = [rank_scores(model.predict_scores()) for model in self.members]
        return [sum(weight * value for weight, value in zip(self.weights, values, strict=True))
                for values in zip(*inputs, strict=True)]

    def predict_candidates(self, count=1, *, scores=None):
        values = self.predict_scores() if scores is None else scores
        if self.ticket_policy in SET_POLICIES:
            return optimize_tickets(values, self.history, count, policy=self.ticket_policy)
        return rank_tickets(values, count)

    def serialize(self):
        members = [json.loads(canonical(model.serialize())) for model in self.members]
        method = PROBABILITY_METHOD if self.native_marginals else ENSEMBLE_METHOD
        identity = [method, self.member_ids]
        if self.ticket_policy != "rank":
            identity.append(self.ticket_policy)
        definition = {"prediction_method": method, "members": members,
                      "weights": list(self.weights), "mathematical_domain": "ensemble",
                      "hypothesis_id": digest(identity)}
        if self.ticket_policy != "rank":
            definition["ticket_policy"] = self.ticket_policy
        return definition

    @classmethod
    def deserialize(cls, payload):
        ensemble = cls(payload.get("members"),
                       mode="probability" if payload.get("prediction_method") == PROBABILITY_METHOD else "rank",
                       ticket_policy=payload.get("ticket_policy", "rank"))
        definition = ensemble.serialize()
        if (payload.get("hypothesis_id") != definition["hypothesis_id"]
                or payload.get("weights") != definition["weights"]):
            raise ValueError("ensemble definition checksum mismatch")
        return ensemble


def load_model(payload):
    if payload.get("prediction_method") in (ENSEMBLE_METHOD, PROBABILITY_METHOD):
        return Ensemble.deserialize(payload)
    return Model.deserialize(payload)
