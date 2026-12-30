"""Sequential FP32 export and independently pinned random access for lab-300m."""

from array import array
from collections.abc import Mapping
from hashlib import sha256
import json
from math import prod
import sys

from .family import manifest
from .portable import _canonical, _sha


_ROWS = 256


def _layout(tokenizer_sha256, checkpoint_sha256):
    _sha(tokenizer_sha256)
    _sha(checkpoint_sha256)
    graph = manifest("lab-300m")
    shapes = graph["tensors"]
    offset = 0
    tiles = []
    for name in sorted(shapes):
        shape = shapes[name]
        for first in range(0, shape[0] if len(shape) == 2 else 1, _ROWS):
            part = [min(_ROWS, shape[0] - first), shape[1]] if len(shape) == 2 else shape
            size = 4 * prod(part)
            tiles.append(dict(name=name, first=first, shape=part, offset=offset, size=size))
            offset += size
    if offset != 4 * graph["parameters"]:
        raise ValueError("inconsistent tensor inventory")
    return shapes, {
        "schema": "model-architectures.weight-tiles/v1", "model": "lab-300m",
        "manifest_sha256": sha256(_canonical(graph)).hexdigest(), "parameters": graph["parameters"],
        "tokenizer_sha256": tokenizer_sha256, "checkpoint_sha256": checkpoint_sha256,
        "byte_order": "little", "dtype": "float32", "tile_rows": _ROWS, "payload_bytes": offset,
        "tiles": tiles,
    }


def _swap_if_big_endian(raw):
    if sys.byteorder == "little":
        return raw
    words = array("f")
    words.frombytes(raw)
    words.byteswap()
    return words.tobytes()


def _finite(torch, value):
    if not torch.isfinite(value).all().item():
        raise ValueError("nonfinite weight tile")


def export_weights(torch, weights, sink, *, tokenizer_sha256, checkpoint_sha256, max_bytes):
    """Write from a stable state_dict to a fresh caller-owned staging sink."""
    shapes, report = _layout(tokenizer_sha256, checkpoint_sha256)
    if type(max_bytes) is not int or max_bytes < report["payload_bytes"]:
        raise ValueError("insufficient weight export byte budget")
    if not callable(getattr(sink, "write", None)):
        raise ValueError("provide a sequential binary sink")
    if not isinstance(weights, Mapping) or set(weights) != set(shapes):
        raise ValueError("state dictionary differs from the exact tensor inventory")
    weights = dict(weights)
    for name, shape in shapes.items():
        value = weights[name]
        if (type(value) not in (torch.Tensor, torch.nn.Parameter) or value.is_meta
                or value.layout != torch.strided or value.dtype != torch.float32 or list(value.shape) != shape):
            raise ValueError(f"{name} requires the declared materialized FP32 shape")
    for tile in report["tiles"]:
        tensor = weights[tile["name"]].detach()
        if tensor.ndim == 2:
            tensor = tensor.narrow(0, tile["first"], tile["shape"][0])
        buffer = bytearray(tile["size"])
        block = torch.frombuffer(buffer, dtype=torch.float32).reshape(tile["shape"])
        block.copy_(tensor)
        _finite(torch, block)
        raw = _swap_if_big_endian(bytes(buffer))
        tile["sha256"] = sha256(raw).hexdigest()
        written = sink.write(raw)
        if type(written) is not int or written != len(raw):
            raise ValueError("incomplete tile write")
    return _canonical(report)


class WeightTiles:
    """Reconstruct the only permitted layout locally, then verify every requested range."""

    def __init__(self, torch, raw_descriptor, read_at, *, expected_sha256, tokenizer_sha256, checkpoint_sha256):
        _sha(expected_sha256)
        if (type(raw_descriptor) is not bytes or len(raw_descriptor) > 1024 * 1024
                or sha256(raw_descriptor).hexdigest() != expected_sha256 or not callable(read_at)):
            raise ValueError("invalid pinned weight descriptor or range reader")
        _, report = _layout(tokenizer_sha256, checkpoint_sha256)
        try:
            supplied = json.loads(raw_descriptor)
        except (UnicodeError, RecursionError) as error:
            raise ValueError("invalid weight descriptor encoding") from error
        if (type(supplied) is not dict or type(supplied.get("tiles")) is not list
                or len(supplied["tiles"]) != len(report["tiles"])):
            raise ValueError("incomplete weight descriptor")
        for local, recorded in zip(report["tiles"], supplied["tiles"]):
            if type(recorded) is not dict:
                raise ValueError("invalid tile descriptor")
            _sha(recorded.get("sha256"))
            local["sha256"] = recorded["sha256"]
        if _canonical(report) != raw_descriptor:
            raise ValueError("noncanonical or incompatible weight descriptor")
        self._torch = torch
        self._read_at = read_at
        self._pins = expected_sha256, tokenizer_sha256, checkpoint_sha256
        self._tiles = {(t["name"], t["first"]): t for t in report["tiles"]}

    @property
    def descriptor_sha256(self):
        return self._pins[0]

    @property
    def tokenizer_sha256(self):
        return self._pins[1]

    @property
    def checkpoint_sha256(self):
        return self._pins[2]

    def tile(self, name, first=0):
        if type(name) is not str or type(first) is not int or (name, first) not in self._tiles:
            raise ValueError("unknown tensor or misaligned tile")
        index = self._tiles[name, first]
        raw = self._read_at(index["offset"], index["size"])
        if type(raw) is not bytes or len(raw) != index["size"] or sha256(raw).hexdigest() != index["sha256"]:
            raise ValueError("weight range size or SHA-256 mismatch")
        torch = self._torch
        data = bytearray(_swap_if_big_endian(raw))
        value = torch.frombuffer(data, dtype=torch.float32).reshape(index["shape"])
        _finite(torch, value)
        return value

    def verify(self):
        for name, first in self._tiles:
            self.tile(name, first)
        return True
