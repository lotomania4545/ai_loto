"""Serializable rank-weighted ensembles of previously evaluated models."""
import json
from itertools import groupby

from .mathematics import UNIVERSE
from .models import Model, rank_tickets
from .storage import canonical, digest

ENSEMBLE_METHOD = "rank-ensemble-v1"
MAX_MEMBERS = 5


def validate_size(size):
    if type(size) is not int or size not in (0, *range(2, MAX_MEMBERS + 1)):
        raise ValueError("ensemble requires 2 to 5 members (or 0 to disable)")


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
    def __init__(self, payloads):
        if not isinstance(payloads, (tuple, list)) or len(payloads) < 2:
            raise ValueError("ensemble requires at least two member models")
        validate_size(len(payloads))
        self.members = tuple(Model.deserialize(payload) for payload in payloads)
        self.member_ids = tuple(model.spec.hypothesis_id for model in self.members)
        if len(set(self.member_ids)) != len(self.members):
            raise ValueError("ensemble members must be distinct")
        weights = [1 / (rank + 1) for rank in range(len(self.members))]
        self.weights = tuple(weight / sum(weights) for weight in weights)

    def fit(self, history):
        prefix = tuple(history)
        for model in self.members:
            model.fit(prefix)
        return self

    def predict_scores(self):
        weighted = [[weight * value for value in rank_scores(model.predict_scores())]
                    for weight, model in zip(self.weights, self.members, strict=True)]
        return [sum(values) for values in zip(*weighted, strict=True)]

    def predict_candidates(self, count=1, *, scores=None):
        return rank_tickets(self.predict_scores() if scores is None else scores, count)

    def serialize(self):
        members = [json.loads(canonical(model.serialize())) for model in self.members]
        return {"prediction_method": ENSEMBLE_METHOD, "members": members,
                "weights": list(self.weights), "mathematical_domain": "ensemble",
                "hypothesis_id": digest([ENSEMBLE_METHOD, self.member_ids])}

    @classmethod
    def deserialize(cls, payload):
        ensemble = cls(payload.get("members"))
        definition = ensemble.serialize()
        if (payload.get("hypothesis_id") != definition["hypothesis_id"]
                or payload.get("weights") != definition["weights"]):
            raise ValueError("ensemble definition checksum mismatch")
        return ensemble


def load_model(payload):
    if payload.get("prediction_method") == ENSEMBLE_METHOD:
        return Ensemble.deserialize(payload)
    return Model.deserialize(payload)
