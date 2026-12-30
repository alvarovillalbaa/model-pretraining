"""Bounded scalar regression with residual attention over labeled demonstrations."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import random

from .attention import _integer, _restore_dominant_score_gradient


FAMILY = "regression-attention/v1"
MAX_WEIGHT_BYTES = 64 * 1024


@dataclass(frozen=True)
class RegressionConfig:
    features: int
    depth: int = 2
    attention: str = "linear"
    max_context: int = 16

    def __post_init__(self):
        _integer(self.features, 1, 4, "features")
        _integer(self.depth, 1, 4, "depth")
        _integer(self.max_context, 1, 32, "max_context")
        if self.attention not in ("linear", "softmax"):
            raise ValueError("attention must be linear or softmax")

    @property
    def width(self):
        return self.features + 1

    @property
    def parameter_count(self):
        return self.depth * (self.width**2 + self.width + 1)


@dataclass(frozen=True)
class RegressionEvaluation:
    prediction: float
    loss: float | None
    gradient: tuple[float, ...] | None


def _real(value):
    if type(value) not in (int, float):
        raise ValueError("expected a finite real number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("expected a finite real number") from exc
    if not math.isfinite(value):
        raise ValueError("expected a finite real number")
    return value


def _vector(row, count):
    if type(row) not in (tuple, list) or len(row) != count:
        raise ValueError("vector width does not match the configuration")
    return tuple(_real(value) for value in row)


def make_weights(config, seed):
    if type(config) is not RegressionConfig:
        raise ValueError("expected RegressionConfig")
    _integer(seed, 0, 2**63 - 1, "seed")
    rng = random.Random(seed)
    return tuple(rng.uniform(-0.3, 0.3) for _ in range(config.parameter_count))


def _dot(a, b):
    return math.fsum(left * right for left, right in zip(a, b))


def _normalized(scores, mode):
    if any(not math.isfinite(score) for score in scores):
        raise ValueError("nonfinite attention score")
    if mode == "linear":
        return tuple(score / len(scores) for score in scores)
    maximum = max(scores)
    exponentials = tuple(math.exp(score - maximum) for score in scores)
    total = math.fsum(exponentials)
    return tuple(value / total for value in exponentials)


def evaluate(config, weights, demonstrations, labels, query, *, target=None, gradient=False):
    """Evaluate one query. Only demonstration labels enter the forward pass."""
    if type(config) is not RegressionConfig:
        raise ValueError("expected RegressionConfig")
    weights = _vector(weights, config.parameter_count)
    if type(demonstrations) not in (tuple, list) or not 1 <= len(demonstrations) <= config.max_context:
        raise ValueError("nonempty demonstrations must fit the configured context")
    count = len(demonstrations)
    rows = tuple(_vector(row, config.features) + (1.0,) for row in demonstrations)
    rows += (_vector(query, config.features) + (1.0,),)
    state = _vector(labels, count) + (0.0,)
    if type(gradient) is not bool or gradient and target is None:
        raise ValueError("gradient requires a supplied target")
    target = None if target is None else _real(target)
    try:
        return _evaluate(config, weights, rows, state, target, gradient)
    except OverflowError as exc:
        raise ValueError("numeric intermediate exceeds the finite float range") from exc


def _evaluate(config, weights, rows, state, target, gradient):
    count, width = len(rows) - 1, config.width
    support = rows[:-1]
    features = tuple(zip(*rows))
    support_features = tuple(zip(*support))
    section = width**2 + width + 1
    caches = []
    for depth in range(config.depth):
        block = weights[depth * section:(depth + 1) * section]
        bilinear = tuple(block[j:width**2:width] for j in range(width))
        projection = block[width**2:-1]
        gain = block[-1]
        projected = tuple(tuple(_dot(row, col) for col in bilinear) for row in rows)
        scores = (tuple(_dot(row, item) for item in support) for row in projected)
        attention = tuple(_normalized(row, config.attention) for row in scores)
        values = tuple(_dot(row, projection) + gain * label for row, label in zip(support, state))
        output = tuple(_dot(row, values) for row in attention)
        if gradient:
            caches.append((state, gain, attention, values, output))
        state = tuple(_real(old + updated) for old, updated in zip(state, output))

    prediction = state[-1]
    if target is None:
        return RegressionEvaluation(prediction, None, None)
    error = _real(prediction - target)
    loss = _real(0.5 * error * error)
    if not gradient:
        return RegressionEvaluation(prediction, loss, None)

    delta = (0.0,) * count + (error,)
    derivatives = []
    for previous, gain, attention, values, output in reversed(caches):
        value_grad = tuple(_dot(delta, column) for column in zip(*attention))
        score_grad = []
        for change, row, prediction_update in zip(delta, attention, output):
            if config.attention == "linear":
                score_grad.append(tuple(change * value / count for value in values))
            else:
                derivatives_for_row = [change * weight * (value - prediction_update)
                                       for weight, value in zip(row, values)]
                _restore_dominant_score_gradient(row, derivatives_for_row)
                score_grad.append(derivatives_for_row)
        score_to_keys = tuple(tuple(_dot(row, col) for col in support_features) for row in score_grad)
        matrix_grad = tuple(_dot(col, right) for col in features for right in zip(*score_to_keys))
        feature_grad = tuple(_dot(col, value_grad) for col in support_features)
        gain_grad = _dot(previous[:-1], value_grad)
        derivatives.append((*matrix_grad, *feature_grad, gain_grad))
        delta = tuple(delta[j] + gain * value_grad[j] for j in range(count)) + (delta[-1],)
    return RegressionEvaluation(prediction, loss, tuple(_real(value) for block in reversed(derivatives) for value in block))


def dump_weights(config, weights):
    """Encode architecture-owned weights without optimizer or training state."""
    if type(config) is not RegressionConfig:
        raise ValueError("expected RegressionConfig")
    values = _vector(weights, config.parameter_count)
    artifact = {"schema": FAMILY, "config": asdict(config), "weights": values}
    return (json.dumps(artifact, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def load_weights(raw, *, expected_sha256):
    """Validate canonical bytes and the caller's exact artifact identity."""
    if type(raw) is not bytes or len(raw) > MAX_WEIGHT_BYTES:
        raise ValueError("weight artifact exceeds the bytes contract")
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("weight artifact digest mismatch")
    try:
        artifact = json.loads(raw)
        if type(artifact) is not dict or artifact.keys() != {"schema", "config", "weights"} or artifact["schema"] != FAMILY:
            raise ValueError("invalid weight schema")
        config = RegressionConfig(**artifact["config"])
        weights = _vector(artifact["weights"], config.parameter_count)
        if dump_weights(config, weights) != raw:
            raise ValueError("noncanonical weight artifact")
    except (TypeError, RecursionError) as exc:
        raise ValueError("invalid weight artifact") from exc
    return config, weights
