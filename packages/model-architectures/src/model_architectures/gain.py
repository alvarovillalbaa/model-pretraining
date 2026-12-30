"""Train a linear refinement gate using out-of-fold signed loss reductions."""

from dataclasses import dataclass
from hashlib import sha256
import math

from .decisions import _bytes, _identifier, _number, signed_gain


@dataclass(frozen=True)
class GainGate:
    coefficients: tuple[float, ...]
    intercept: float
    training_sha256: str

    def predict(self, features):
        if type(features) not in (tuple, list) or len(features) != len(self.coefficients):
            raise ValueError("unexpected first-pass feature width")
        return _number(math.fsum([self.intercept, *(w * _number(x) for w, x in zip(self.coefficients, features))]))

    def route(self, first_pass, features):
        """Adapt the first pass to decisions.decide(policy='gain'). No gold labels at inference."""
        def read(spans, question):
            result = first_pass(spans, question)
            vector = features(spans, question, result)
            return {**result, "predicted_gain": self.predict(vector)}
        return read


def fit(rows, *, ridge, least_squares):
    """Supply an explicit LeastSquares-compatible solver. The gate never imports a trainer."""
    if type(rows) not in (list, tuple) or not 2 <= len(rows) <= 4096 or _number(ridge) <= 0:
        raise ValueError("expected bounded training rows and a positive ridge penalty")
    cases, folds, features, targets = set(), set(), [], []
    for row in rows:
        if type(row) is not dict or set(row) != {"case_id", "split", "fold", "fitted_folds",
                                               "features", "first_probability", "refined_probability"}:
            raise ValueError("invalid paired observation")
        case = _identifier(row["case_id"])
        vector = row["features"]
        if (case in cases or type(vector) not in (list, tuple) or not 1 <= len(vector) <= 32
                or features and len(vector) != len(features[0])):
            raise ValueError("duplicate training case or incompatible feature shape")
        cases.add(case)
        features.append(tuple(_number(x) for x in vector))
        targets.append(signed_gain(row["first_probability"], row["refined_probability"],
                                   fold=row["fold"], split=row["split"], fitted_folds=row["fitted_folds"]))
        folds.add(row["fold"])
    if len(folds) < 2 or any(not set(row["fitted_folds"]) <= folds for row in rows):
        raise ValueError("expected at least two observed training folds and no outside fits")
    pin = sha256(_bytes({"rows": rows, "ridge": ridge})).hexdigest()
    model = least_squares(features, targets, ridge=ridge, fit_intercept=True).fit()
    coefficients = tuple(_number(x) for x in model.coefficients)
    if len(coefficients) != len(features[0]):
        raise ValueError("invalid fitted width")
    return GainGate(coefficients, _number(model.intercept), pin)
