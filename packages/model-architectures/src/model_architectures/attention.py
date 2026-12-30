"""Bounded two-layer causal attention reference with analytic loss-sum gradients.

Derived from the frozen A04 numerical instrument; see docs/sources/a01-reference.json.
The canonical independently reusable implementation now belongs to this package.
No optimizer, trainer, network access or implicit model download is implemented.
"""

from dataclasses import dataclass
from fractions import Fraction
import math
import random


@dataclass(frozen=True)
class Parameters:
    vocab_size: int
    max_positions: int
    dimension: int
    values: tuple[float, ...]


@dataclass(frozen=True)
class ParameterSection:
    name: str
    start: int
    rows: int
    columns: int

    @property
    def size(self):
        return self.rows * self.columns


@dataclass(frozen=True)
class Evaluation:
    logits: tuple[tuple[float, ...], ...]
    hidden_states: tuple[tuple[tuple[float, ...], ...], ...]
    loss_sum: float
    count: int
    gradient: tuple[float, ...] | None


def _integer(value, minimum, maximum, name):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")


def parameter_sections(params):
    """Return stable row-major offsets for every parameter family."""
    # Covers 256 byte IDs, seven structural IDs and up to 64 merge IDs.
    _integer(params.vocab_size, 2, 327, "vocab_size")
    _integer(params.max_positions, 1, 128, "max_positions")
    _integer(params.dimension, 1, 16, "dimension")
    d, v, p = params.dimension, params.vocab_size, params.max_positions
    shapes = [("token_embedding", v, d), ("position_embedding", p, d)]
    shapes += [(f"layer{layer}.{name}", d, d)
               for layer in range(2) for name in ("q", "k", "v", "o")]
    shapes += [("head", d, v), ("bias", 1, v)]
    sections = []
    start = 0
    for name, rows, columns in shapes:
        sections.append(ParameterSection(name, start, rows, columns))
        start += rows * columns
    return tuple(sections)


def make_parameters(vocab_size, max_positions, dimension=3, seed=0):
    """Seed a local RNG; global random state is never consulted or changed."""
    _integer(seed, 0, 2**63 - 1, "seed")
    shell = Parameters(vocab_size, max_positions, dimension, ())
    sections = parameter_sections(shell)
    size = sections[-1].start + sections[-1].size
    rng = random.Random(seed)
    return Parameters(vocab_size, max_positions, dimension,
                      tuple(rng.uniform(-0.35, 0.35) for _ in range(size)))


def _zeros(rows, columns):
    return [[0.0] * columns for _ in range(rows)]


def _exact_dot_product(left, right):
    return sum(Fraction(a) * Fraction(b) for a, b in zip(left, right))


def _dot_product(left, right):
    try:
        value = math.fsum(a * b for a, b in zip(left, right))
    except (OverflowError, ValueError):
        pass
    else:
        if math.isfinite(value):
            return value

    # Recover cancellation before rounding the matrix entry to a float.
    try:
        return float(_exact_dot_product(left, right))
    except (OverflowError, ValueError) as error:
        raise ValueError("nonfinite numeric intermediate") from error


def _matmul(left, right):
    columns = _transpose(right)
    return [[_dot_product(row, column) for column in columns] for row in left]


def _transpose(matrix):
    return [list(column) for column in zip(*matrix)]


def _add_in_place(destination, addition):
    for row, extra in zip(destination, addition):
        for column in range(len(row)):
            row[column] += extra[column]


def _finite(matrix):
    if any(not math.isfinite(value) for row in matrix for value in row):
        raise ValueError("nonfinite numeric intermediate")


def _freeze(matrix):
    return tuple(tuple(row) for row in matrix)


def _parameter_arrays(params, sections):
    return {section.name: [
        list(params.values[start:start + section.columns])
        for start in range(section.start, section.start + section.size, section.columns)
    ] for section in sections}


def _scaled_attention_score(query, key, scale):
    try:
        score = math.fsum(a * b for a, b in zip(query, key)) * scale
    except (OverflowError, ValueError):
        pass
    else:
        if math.isfinite(score):
            return score

    # The projections are finite. Cancel and scale before rounding to float.
    try:
        return float(_exact_dot_product(query, key) * Fraction(scale))
    except OverflowError as error:
        raise ValueError("nonfinite attention score") from error


def _attention_weights(query, keys, scale):
    scores = [_scaled_attention_score(query, key, scale) for key in keys]
    maximum = max(scores)
    exponentials = [math.exp(score - maximum) for score in scores]
    denominator = math.fsum(exponentials)
    return [exponential / denominator for exponential in exponentials]


def _restore_dominant_score_gradient(weights, derivatives):
    for index, weight in enumerate(weights):
        if weight == 1.0:
            # A common shift leaves softmax unchanged, so the derivatives sum to zero.
            derivatives[index] = -math.fsum(derivatives[:index] + derivatives[index + 1:])
            return


def _validate(token_ids, positions, attention_mask, targets, params):
    if not isinstance(params, Parameters):
        raise ValueError("params must be Parameters")
    sections = parameter_sections(params)
    size = sections[-1].start + sections[-1].size
    if type(params.values) is not tuple or len(params.values) != size:
        raise ValueError("parameter vector has the wrong shape")
    if any(type(value) not in (int, float) or not math.isfinite(value)
           for value in params.values):
        raise ValueError("parameters must be finite real numbers")
    sequences = (token_ids, positions, attention_mask, targets)
    if any(type(sequence) not in (tuple, list) for sequence in sequences):
        raise ValueError("inputs must be lists or tuples")
    length = len(token_ids)
    _integer(length, 1, 128, "sequence length")
    if any(len(sequence) != length for sequence in sequences):
        raise ValueError("all inputs must have the same sequence length")
    for token in token_ids:
        _integer(token, 0, params.vocab_size - 1, "token id")
    for position in positions:
        _integer(position, 0, params.max_positions - 1, "position")
    for target in targets:
        if type(target) is not int or target != -100 and not 0 <= target < params.vocab_size:
            raise ValueError("target must be -100 or a vocabulary index")
    for row in attention_mask:
        if type(row) not in (list, tuple) or len(row) != length or any(type(x) is not bool for x in row):
            raise ValueError("attention mask must be a square boolean matrix")
    return sections


def evaluate(token_ids, positions, attention_mask, targets, params, gradient=True):
    """Evaluate supplied visibility/targets, including intentionally faulty ones.

    A row with no allowed keys has zero attention context. The residual still
    exists; padding rows must have ignored targets and be inaccessible as keys
    to obtain zero padding contribution. This function does not infer padding,
    causality, document identities or target policy from token IDs.
    """
    sections = _validate(token_ids, positions, attention_mask, targets, params)
    if type(gradient) is not bool:
        raise ValueError("gradient must be a boolean")
    try:
        return _evaluate(token_ids, positions, attention_mask, targets, params,
                         sections, gradient)
    except (OverflowError, ZeroDivisionError) as error:
        raise ValueError("nonfinite numeric intermediate") from error


def _evaluate(token_ids, positions, attention_mask, targets, params, sections, gradient):
    d, v, n = params.dimension, params.vocab_size, len(token_ids)
    arrays = _parameter_arrays(params, sections)
    derivatives = {section.name: _zeros(section.rows, section.columns)
                   for section in sections} if gradient else {}
    x = [[arrays["token_embedding"][token][j] + arrays["position_embedding"][position][j]
          for j in range(d)] for token, position in zip(token_ids, positions)]
    _finite(x)
    hidden = [_freeze(x)]
    caches = []
    scale = 1.0 / math.sqrt(d)
    for layer in range(2):
        prefix = f"layer{layer}."
        q, k, val = (_matmul(x, arrays[prefix + name]) for name in ("q", "k", "v"))
        for matrix in (q, k, val):
            _finite(matrix)
        attention = _zeros(n, n)
        for row, visible in enumerate(attention_mask):
            indices = [column for column, allowed in enumerate(visible) if allowed]
            if not indices:
                continue
            weights = _attention_weights(q[row], [k[column] for column in indices], scale)
            for column, weight in zip(indices, weights):
                attention[row][column] = weight
        context = _matmul(attention, val)
        output = _matmul(context, arrays[prefix + "o"])
        _finite(output)
        preactivation = [[x[i][j] + output[i][j] for j in range(d)] for i in range(n)]
        _finite(preactivation)
        y = [[math.tanh(value) for value in row] for row in preactivation]
        if gradient:
            caches.append((x, q, k, val, attention, context, y))
        x = y
        hidden.append(_freeze(x))
    logits = _matmul(x, arrays["head"])
    for row in logits:
        for j in range(v):
            row[j] += arrays["bias"][0][j]
    _finite(logits)
    d_logits = _zeros(n, v)
    losses = []
    count = 0
    for row, target in enumerate(targets):
        if target == -100:
            continue
        count += 1
        scores = logits[row]
        peak = max(range(v), key=scores.__getitem__)
        maximum = scores[peak]
        exponentials = [math.exp(value - maximum) for value in scores]
        tail = math.fsum(exponentials[:peak] + exponentials[peak + 1:])
        denominator = 1.0 + tail
        # Keep the mass outside the peak even if adding it to one rounds away.
        losses.append(math.log1p(tail) - (scores[target] - maximum))
        if gradient:
            d_logits[row] = [value / denominator for value in exponentials]
            if target == peak:
                d_logits[row][target] = -tail / denominator
            else:
                d_logits[row][target] -= 1.0
    loss_sum = math.fsum(losses)
    if not math.isfinite(loss_sum):
        raise ValueError("nonfinite loss")
    if not gradient:
        return Evaluation(_freeze(logits), tuple(hidden), loss_sum, count, None)

    derivatives["head"] = _matmul(_transpose(x), d_logits)
    derivatives["bias"][0] = [math.fsum(row[column] for row in d_logits) for column in range(v)]
    dx = _matmul(d_logits, _transpose(arrays["head"]))
    for layer in reversed(range(2)):
        prefix = f"layer{layer}."
        old_x, q, k, val, attention, context, y = caches[layer]
        dz = [[dx[i][j] * (1.0 - y[i][j] ** 2) for j in range(d)] for i in range(n)]
        derivatives[prefix + "o"] = _matmul(_transpose(context), dz)
        d_context = _matmul(dz, _transpose(arrays[prefix + "o"]))
        d_attention = _matmul(d_context, _transpose(val))
        d_val = _matmul(_transpose(attention), d_context)
        d_scores = _zeros(n, n)
        for row in range(n):
            center = math.fsum(attention[row][column] * d_attention[row][column]
                               for column in range(n))
            for column in range(n):
                d_scores[row][column] = attention[row][column] * (d_attention[row][column] - center)
            _restore_dominant_score_gradient(attention[row], d_scores[row])
        d_q = _matmul(d_scores, k)
        d_k = _matmul(_transpose(d_scores), q)
        for matrix in (d_q, d_k):
            for row in matrix:
                for column in range(d):
                    row[column] *= scale
        derivatives[prefix + "q"] = _matmul(_transpose(old_x), d_q)
        derivatives[prefix + "k"] = _matmul(_transpose(old_x), d_k)
        derivatives[prefix + "v"] = _matmul(_transpose(old_x), d_val)
        dx = [row[:] for row in dz]
        for delta, name in ((d_q, "q"), (d_k, "k"), (d_val, "v")):
            _add_in_place(dx, _matmul(delta, _transpose(arrays[prefix + name])))
    for token, position, delta in zip(token_ids, positions, dx):
        for j in range(d):
            derivatives["token_embedding"][token][j] += delta[j]
            derivatives["position_embedding"][position][j] += delta[j]
    flat = tuple(value for section in sections
                 for row in derivatives[section.name] for value in row)
    if any(not math.isfinite(value) for value in flat):
        raise ValueError("nonfinite gradient")
    return Evaluation(_freeze(logits), tuple(hidden), loss_sum, count, flat)
