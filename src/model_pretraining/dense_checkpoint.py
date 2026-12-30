"""Exclusive local storage for a dense FP32 boundary. No executable serialization."""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile

from .reference import _SCHEDULES
from .replay import _integer, _real, _sha, canonical, digest


_MAGIC = b"DENSEF32\x01"
_HEADER = 256 * 1024
_TILE = 262144


@dataclass(frozen=True)
class DenseCheckpoint:
    record: dict
    sampler_state: dict
    weights: dict
    moments: dict


def _limit(max_bytes):
    _integer(max_bytes, 1, 2**63 - 1, "max_bytes")
    if sys.byteorder != "little":
        raise ValueError("dense checkpoint v1 requires a little-endian host")


def _fields(value, keys):
    if not isinstance(value, dict) or set(value) != set(keys.split()):
        raise ValueError("unexpected checkpoint fields")


def _boundary(record, sampler):
    _fields(record, "schema spec_sha256 update next_batch_sha256 sampler_sha256")
    _fields(sampler, "schema identity_sha256 update token_cursor document_cursor next_batch_sha256 next_documents_sha256")
    for pin in (record["spec_sha256"], record["next_batch_sha256"], sampler["identity_sha256"],
                sampler["next_documents_sha256"]):
        _sha(pin)
    step = record["update"]
    _integer(step, 1, max(row[0] for row in _SCHEDULES.values()), "update")
    _integer(sampler["update"], step, step, "sampler update")
    schedules = [row for row in _SCHEDULES.values() if step <= row[0] and step % row[3] == 0]
    if len(schedules) != 1:
        raise ValueError("unknown or ambiguous checkpoint boundary")
    updates, budget, width, _, _ = schedules[0]
    tokens = step * budget
    _integer(sampler["token_cursor"], tokens, tokens, "token cursor")
    _integer(sampler["document_cursor"], tokens // width, tokens // 2, "document cursor")
    end = digest({"exhausted": True, "identity_sha256": sampler["identity_sha256"]})
    if (record["schema"] != "model-pretraining.dense-boundary/v1"
            or sampler["schema"] != "model-pretraining.dense-sampler-state/v1"
            or (sampler["next_batch_sha256"] == end) != (step == updates)
            or (sampler["next_documents_sha256"] == digest(())) != (step == updates)
            or digest(sampler) != record["sampler_sha256"]
            or record["next_batch_sha256"] != sampler["next_batch_sha256"]):
        raise ValueError("sampler and boundary mismatch")


def _inventory(header):
    _fields(header, "record sampler_state weights param_groups")
    _boundary(header["record"], header["sampler_state"])
    shapes = header["weights"]
    if type(shapes) is not list or not 1 <= len(shapes) <= 1024:
        raise ValueError("expected ordered parameter inventory")
    names, size = set(), 0
    for row in shapes:
        if type(row) is not list or len(row) != 2:
            raise ValueError("expected parameter name and dimensions")
        name, dims = row
        if (type(name) is not str or not name.strip() or name in names
                or type(dims) is not list or len(dims) not in (1, 2)):
            raise ValueError("invalid parameter name or shape")
        for dim in dims:
            _integer(dim, 1, 65536, "FP32 dimension")
        names.add(name)
        size += 4 * (3 * math.prod(dims) + 1)
    groups = header["param_groups"]
    if type(groups) is not list or len(groups) != 1:
        raise ValueError("expected one AdamW parameter group")
    group = groups[0]
    _fields(group, "lr betas eps weight_decay amsgrad maximize foreach capturable differentiable fused params")
    if (canonical(group["params"]) != canonical(list(range(len(shapes))))
            or type(group["betas"]) not in (list, tuple) or len(group["betas"]) != 2
            or any(not 0 <= _real(v, "beta") < 1 for v in group["betas"])
            or _real(group["lr"], "lr") < 0 or _real(group["eps"], "eps") <= 0
            or _real(group["weight_decay"], "weight_decay") < 0 or group["fused"] is not None
            or any(group[k] is not False for k in ("amsgrad", "maximize", "foreach", "capturable", "differentiable"))):
        raise ValueError("incompatible AdamW configuration")
    return size


def _slots(header):
    for index, (name, dims) in enumerate(header["weights"]):
        yield index, name, "weight", dims
        yield index, name, "exp_avg", dims
        yield index, name, "exp_avg_sq", dims
        yield index, name, "step", []


def _check_tile(torch, tile, role, step):
    if (not torch.isfinite(tile).all().item()
            or role == "exp_avg_sq" and (tile < 0).any().item()
            or role == "step" and tile.item() != step):
        raise ValueError("invalid FP32 value or AdamW step")


def checkpoint_writer(torch, path, *, sampler_state, max_bytes):
    """Return a synchronous DenseSteps.checkpoint callback that yields a file SHA-256."""
    _limit(max_bytes)
    path = Path(path)
    sampler = json.loads(canonical(sampler_state))

    def write(record, weights, moments):
        if os.path.lexists(path):
            raise FileExistsError(path)
        _fields(moments, "state param_groups")
        state = moments["state"]
        if (not isinstance(weights, dict) or not isinstance(state, dict)
                or any(type(i) is not int for i in state) or state.keys() != set(range(len(weights)))):
            raise ValueError("parameter and state inventories differ")
        for row in state.values():
            _fields(row, "exp_avg exp_avg_sq step")
        if not all(torch.is_tensor(t) for t in weights.values()):
            raise ValueError("expected weight tensors")
        header = {"record": record, "sampler_state": sampler, "param_groups": moments["param_groups"],
                  "weights": [[name, list(t.shape)] for name, t in weights.items()]}
        size = _inventory(header)
        raw = canonical(header)
        prefix = _MAGIC + struct.pack("<I", len(raw)) + raw
        if len(raw) > _HEADER or len(prefix) + size > max_bytes:
            raise ValueError("checkpoint exceeds byte limit")
        fingerprint = sha256(prefix)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".dense-") as stream:
            stream.write(prefix)
            for index, name, role, dims in _slots(header):
                tensor = weights[name] if role == "weight" else state[index][role]
                if (not torch.is_tensor(tensor) or tensor.dtype != torch.float32 or list(tensor.shape) != dims
                        or tensor.device.type == "meta" or not tensor.is_contiguous()):
                    raise ValueError("expected contiguous physical FP32 tensors of the declared shapes")
                for piece in tensor.detach().view(-1).split(_TILE):
                    buffer = bytearray(piece.numel() * 4)
                    tile = torch.frombuffer(buffer, dtype=torch.float32)
                    tile.copy_(piece)
                    _check_tile(torch, tile, role, record["update"])
                    fingerprint.update(buffer)
                    stream.write(buffer)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(stream.name, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return fingerprint.hexdigest()

    return write


def read_checkpoint(torch, path, *, expected_sha256, max_bytes):
    """Verify a selected file before allocation, then recheck the bytes decoded into CPU tensors."""
    _limit(max_bytes)
    _sha(expected_sha256)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        file = os.fstat(fd)
        if not stat.S_ISREG(file.st_mode) or not 0 < file.st_size <= max_bytes:
            raise ValueError("expected a regular file within the byte limit")
        selected = sha256()
        remaining = file.st_size
        while remaining:
            block = stream.read(min(_TILE * 4, remaining))
            if not block:
                raise ValueError("short checkpoint")
            selected.update(block)
            remaining -= len(block)
        if selected.hexdigest() != expected_sha256 or stream.read(1):
            raise ValueError("checkpoint digest mismatch")
        stream.seek(0)
        prefix = stream.read(len(_MAGIC) + 4)
        if len(prefix) != len(_MAGIC) + 4 or not prefix.startswith(_MAGIC):
            raise ValueError("unknown checkpoint format")
        length, = struct.unpack("<I", prefix[-4:])
        _integer(length, 1, min(_HEADER, file.st_size - len(prefix)), "header bytes")
        raw = stream.read(length)
        header = json.loads(raw)
        if canonical(header) != raw or len(prefix) + length + _inventory(header) != file.st_size:
            raise ValueError("noncanonical or inconsistent checkpoint length")
        actual = sha256(prefix + raw)
        weights, state = {}, {}
        for index, name, role, dims in _slots(header):
            buffer = bytearray(4 * math.prod(dims))
            if stream.readinto(buffer) != len(buffer):
                raise ValueError("truncated FP32 payload")
            actual.update(buffer)
            flat = torch.frombuffer(buffer, dtype=torch.float32)
            for tile in flat.split(_TILE):
                _check_tile(torch, tile, role, header["record"]["update"])
            tensor = flat.view(dims)
            if role == "weight":
                weights[name] = tensor
            else:
                state.setdefault(index, {})[role] = tensor
        if actual.hexdigest() != expected_sha256 or stream.read(1):
            raise ValueError("checkpoint changed during readback")
    group, = header["param_groups"]
    group["betas"] = tuple(group["betas"])
    return DenseCheckpoint(header["record"], header["sampler_state"], weights,
                           {"param_groups": [group], "state": state})
