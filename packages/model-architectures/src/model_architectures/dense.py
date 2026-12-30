"""Streaming CPU forward for the complete, randomly initialized lab-300m graph.

The reference recomputes each matrix row at its own address to avoid keeping a
second copy of the model. The same row backs token lookup and the output head.
"""

from array import array
from hashlib import sha256, shake_128
import json
import math
from operator import mul
import re
import sys

from .family import manifest

_INVENTORY = manifest("lab-300m")
_SHAPES = _INVENTORY["tensors"]
_WIDTH = 1024
_HEAD = 128
_CONTEXT = 2048


def _dot(left, right):
    return math.fsum(map(mul, left, right))


def _rms(x, weights):
    scale = 1 / math.sqrt(_dot(x, x) / len(x) + 1e-5)
    return tuple(value * scale * weight for value, weight in zip(x, weights, strict=True))


def _rope(x, position):
    result = array("d")
    for i in range(0, len(x), 2):
        angle = position * 10000 ** (-(i % _HEAD) / _HEAD)
        c, s = math.cos(angle), math.sin(angle)
        result.extend((c * x[i] - s * x[i + 1], s * x[i] + c * x[i + 1]))
    return result


def _attention(q, history):
    """Eight query heads share two key and value heads. History ends at this token."""
    result = []
    for head in range(8):
        query = q[head * _HEAD:(head + 1) * _HEAD]
        start = (head // 4) * _HEAD
        scores = [_dot(query, k[start:start + _HEAD]) / math.sqrt(_HEAD) for k, _ in history]
        largest = max(scores)
        weights = [math.exp(score - largest) for score in scores]
        denominator = math.fsum(weights)
        for i in range(start, start + _HEAD):
            result.append(math.fsum(w * value[i] for w, (_, value) in zip(weights, history))
                          / denominator)
    return result


def _silu(x):
    if x < 0:
        e = math.exp(x)
        return x * e / (1 + e)
    return x / (1 + math.exp(-x))


def _token(token):
    if type(token) is not int or not 0 <= token < 65536:
        raise ValueError("token outside the pinned vocabulary")


def _canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class DenseReference:
    """Immutable initialization, scalar float64 reductions and per-request KV state."""

    def __init__(self, *, seed, tokenizer_sha256):
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("integer initializer seed required")
        if type(tokenizer_sha256) is not str or not re.fullmatch("[0-9a-f]{64}", tokenizer_sha256):
            raise ValueError("lowercase tokenizer SHA-256 required")
        self._spec = _canonical({
            "schema": "model-architectures.dense-init/v1",
            "manifest_sha256": sha256(_canonical(_INVENTORY)).hexdigest(),
            "seed": seed, "tokenizer_sha256": tokenizer_sha256,
        })
        self._prefix = sha256(self._spec).digest()
        self._scales = {name: (1.0,) * size[0] for name, size in _SHAPES.items() if len(size) == 1}

    def initialization(self):
        """Portable initialization only. Updated weights cannot be represented here."""
        return self._spec

    @classmethod
    def restore(cls, raw, *, expected_sha256, tokenizer_sha256):
        if type(raw) is not bytes or len(raw) > 1024 or sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("initialization digest mismatch")
        try:
            record = json.loads(raw)
        except (UnicodeError, RecursionError) as error:
            raise ValueError("invalid initialization") from error
        if type(record) is not dict:
            raise ValueError("initialization object required")
        result = cls(seed=record.get("seed"), tokenizer_sha256=tokenizer_sha256)
        if result.initialization() != raw:
            raise ValueError("incompatible initialization or tokenizer")
        return result

    def _row(self, name, index):
        rows, columns = _SHAPES[name]
        if not 0 <= index < rows:
            raise ValueError("matrix row out of range")
        address = self._prefix + name.encode("ascii") + index.to_bytes(4, "little")
        values = array("h")
        values.frombytes(shake_128(address).digest(2 * columns))
        if sys.byteorder == "big":
            values.byteswap()
        return values

    @staticmethod
    def _scale(name):
        return 2 ** (-23 if name.endswith((".o", ".down")) else -20)

    def parameter_row(self, name, index=0):
        """Return one row for an external trainer. Norm vectors have a single row."""
        if type(name) is not str or name not in _SHAPES or type(index) is not int:
            raise ValueError("invalid parameter address")
        if name in self._scales:
            if index != 0:
                raise ValueError("invalid norm index")
            return self._scales[name]
        scale = self._scale(name)
        return tuple(v * scale for v in self._row(name, index))

    def _project(self, name, vector):
        rows, columns = _SHAPES[name]
        if len(vector) != columns:
            raise ValueError("projection dimension mismatch")
        scale = self._scale(name)
        return tuple(_dot(self._row(name, i), vector) * scale for i in range(rows))

    def decoder(self):
        return _Decoder(self)

    def forward(self, tokens):
        """Compute the last next-token logits of a fresh, unpadded prefix."""
        return self.decoder().extend(tokens)

    def generate(self, prompt, *, max_new_tokens, eos_id):
        _token(eos_id)
        if (type(max_new_tokens) is not int or max_new_tokens < 1
                or len(prompt) + max_new_tokens > _CONTEXT):
            raise ValueError("generation must fit the 2048-token context")
        decoder = self.decoder()
        logits = decoder.extend(prompt)
        generated = []
        for step in range(max_new_tokens):
            token = max(range(len(logits)), key=logits.__getitem__)
            generated.append(token)
            if token == eos_id or step + 1 == max_new_tokens:
                break
            logits = decoder.extend((token,))
        return tuple(generated)


class _Decoder:
    def __init__(self, model):
        self._model = model
        self._layers = [[] for _ in range(20)]

    def extend(self, tokens):
        if (type(tokens) not in (list, tuple) or not tokens
                or len(tokens) + len(self._layers[0]) > _CONTEXT):
            raise ValueError("a nonempty prefix fitting the remaining context is required")
        for token in tokens:
            _token(token)
        start = len(self._layers[0])
        try:
            for token in tokens:
                hidden = self._append(token)
            logits = self._model._project("embedding", _rms(hidden, self._model.parameter_row("final_norm")))
            if not all(map(math.isfinite, logits)):
                raise ValueError("nonfinite reference output")
            return logits
        except BaseException:
            for layer in self._layers:
                del layer[start:]
            raise

    def _append(self, token):
        position = len(self._layers[0])
        x = self._model.parameter_row("embedding", token)
        project = self._model._project
        for i, history in enumerate(self._layers, 1):
            prefix = f"layer.{i}."
            norm = _rms(x, self._model.parameter_row(prefix + "attn_norm"))
            q = _rope(project(prefix + "q", norm), position)
            k = _rope(project(prefix + "k", norm), position)
            history.append((k, array("d", project(prefix + "v", norm))))
            attended = project(prefix + "o", _attention(q, history))
            x = tuple(x[j] + attended[j] for j in range(_WIDTH))
            norm = _rms(x, self._model.parameter_row(prefix + "ffn_norm"))
            gate, up = project(prefix + "gate", norm), project(prefix + "up", norm)
            down = project(prefix + "down", tuple(_silu(g) * u for g, u in zip(gate, up)))
            x = tuple(x[j] + down[j] for j in range(_WIDTH))
        return x
