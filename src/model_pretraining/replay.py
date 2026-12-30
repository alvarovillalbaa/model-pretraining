"""Bounded AdamW training with explicit callbacks and complete JSON resume state.

The objective is trusted caller code. It must be stateless except for the supplied
parameters and RNG; no model, dataset, tokenizer or network operation is inferred.
"""

import copy
from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import sys
import tempfile
from typing import Callable


MAX_CHECKPOINT_BYTES = 8 * 1024 * 1024
MAX_PARAMETERS = 65536
_MAX_RECORDS = 1024
_MAX_DATASET_BYTES = 1024 * 1024
_MAX_OBJECTIVE_COUNT = 1_000_000
_LEGACY_CHECKPOINT_SCHEMA = "training-checkpoint/v1"
_CHECKPOINT_SCHEMA = "training-checkpoint/v2"
_EPOCH_CHECKPOINT_SCHEMA = "training-checkpoint/v3"
_SCHEDULE_RULE = "weighted-linear/v2"
_EPOCH_SAMPLER_RULE = "epoch-seeded-shuffle/v1"


def canonical(value):
    def shape(item, depth=0):
        if depth > 32:
            raise ValueError("JSON nesting exceeds 32 levels")
        if type(item) is dict:
            if any(type(key) is not str for key in item):
                raise ValueError("JSON object keys must be strings")
            for child in item.values():
                shape(child, depth + 1)
        elif type(item) in (list, tuple):
            for child in item:
                shape(child, depth + 1)
        elif type(item) is int:
            if not -(2**63) <= item < 2**63:
                raise ValueError("JSON integer exceeds the signed 64-bit domain")
        elif item is not None and type(item) not in (str, bool, float):
            raise ValueError("unsupported native JSON value")
    shape(value)
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError, RecursionError) as error:
        raise ValueError("finite UTF-8 JSON required") from error


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")


def _real(value, name):
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be finite real numeric data")
    try:
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    except OverflowError as error:
        raise ValueError(f"{name} exceeds floating-point range") from error
    return float(value)


def _vector(value, size, name):
    if type(value) not in (list, tuple) or len(value) != size:
        raise ValueError(f"{name} has an incompatible parameter dimension")
    return [_real(item, name) for item in value]


def _initial_vector(values):
    if type(values) not in (tuple, list):
        raise ValueError("initial parameters must be a vector")
    _integer(len(values), 1, MAX_PARAMETERS, "parameter count")
    return _vector(values, len(values), "initial parameters")


def _sha(value):
    if type(value) is not str or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("explicit lowercase SHA-256 required")


def runtime_identity():
    return {"implementation": platform.python_implementation(), "python": platform.python_version(),
            "platform": sys.platform, "byteorder": sys.byteorder,
            "float_mant_dig": sys.float_info.mant_dig}


def validate_context(context):
    required = {"backend", "backend_package_sha256", "model_config", "tokenizer"}
    if type(context) is not dict or not required <= set(context) or len(canonical(context)) > 16384:
        raise ValueError("explicit backend/code/model/tokenizer context of at most 16 KiB required")
    if type(context["backend"]) is not str or not context["backend"].strip() or len(context["backend"].encode()) > 256:
        raise ValueError("explicit versioned backend identity required")
    _sha(context["backend_package_sha256"])
    if type(context["model_config"]) is not dict or not context["model_config"]:
        raise ValueError("explicit model configuration required")
    tokenizer = context["tokenizer"]
    if type(tokenizer) is not dict or set(tokenizer) != {"revision", "sha256"}:
        raise ValueError("tokenizer revision/content hash required")
    if type(tokenizer["revision"]) is not str or not tokenizer["revision"].strip() or len(tokenizer["revision"].encode()) > 256:
        raise ValueError("invalid tokenizer revision")
    _sha(tokenizer["sha256"])


@dataclass(frozen=True)
class RunConfig:
    batch_size: int = 2
    accumulation_steps: int = 2
    learning_rate: float = 0.02
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    weight_decay: float = 0.0
    clip_norm: float = 1.0
    warmup_updates: int = 2
    total_updates: int = 24
    final_lr_ratio: float = 0.1
    sampler_seed: int = 17
    model_seed: int = 29


def validate_config(config):
    if type(config) is not RunConfig:
        raise ValueError("provide an explicit RunConfig")
    _integer(config.batch_size, 1, 1024, "batch_size")
    _integer(config.accumulation_steps, 1, 64, "accumulation_steps")
    _integer(config.total_updates, 1, 100000, "total_updates")
    _integer(config.warmup_updates, 0, config.total_updates - 1, "warmup_updates")
    for seed in (config.sampler_seed, config.model_seed):
        _integer(seed, 0, 2**63 - 1, "seed")
    for name in ("learning_rate", "beta1", "beta2", "epsilon", "weight_decay", "clip_norm", "final_lr_ratio"):
        _real(getattr(config, name), name)
    if not (0 < config.learning_rate <= 10 and 0 <= config.beta1 < 1 and 0 <= config.beta2 < 1
            and 0 < config.epsilon <= 1 and 0 <= config.weight_decay <= 1
            and 0 < config.clip_norm <= 1000 and 0 <= config.final_lr_ratio <= 1):
        raise ValueError("optimizer/schedule values exceed the declared domain")


def learning_rate(config, update):
    """Round the warmup or linearly interpolated decay rate once."""
    validate_config(config)
    _integer(update, 1, config.total_updates, "update")
    base = Fraction(config.learning_rate)
    warmup = config.warmup_updates
    if update <= warmup:
        return float(base * update / warmup)
    remaining = config.total_updates - update
    elapsed = update - warmup
    ratio = Fraction(config.final_lr_ratio)
    return float(base * (remaining + elapsed * ratio) / (remaining + elapsed))


def _legacy_learning_rate(config, update):
    if update <= config.warmup_updates:
        return config.learning_rate * update / config.warmup_updates
    progress = (update - config.warmup_updates) / (config.total_updates - config.warmup_updates)
    return config.learning_rate * (1 - progress * (1 - config.final_lr_ratio))


@dataclass(frozen=True)
class ObjectiveResult:
    loss_sum: float
    count: int
    gradient: tuple[float, ...]


def _rng_state(rng):
    version, numbers, gaussian = rng.getstate()
    return [version, list(numbers), gaussian]


def _initial_sampler(seed, count):
    rng = random.Random(seed)
    order = list(range(count))
    rng.shuffle(order)
    return rng, order


def _epoch_sampler(seed, count, epoch):
    epoch_seed = int(digest([_EPOCH_SAMPLER_RULE, seed, epoch]), 16)
    return _initial_sampler(epoch_seed, count)


def _rng(value):
    if (type(value) is not list or len(value) != 3 or type(value[0]) is not int
            or value[0] != 3 or type(value[1]) is not list or len(value[1]) != 625):
        raise ValueError("expected Python Random version-3 state")
    words = value[1]
    for number in words[:-1]:
        _integer(number, 0, 2**32 - 1, "RNG word")
    _integer(words[-1], 0, 624, "RNG index")
    # Refresh uses only the high bit of the first word. The cursor is metadata.
    if not (words[0] & 0x80000000 or any(words[1:-1])):
        raise ValueError("all-zero generator state cannot resume training")
    if value[2] is not None:
        _real(value[2], "Gaussian RNG cache")
    rng = random.Random(0)
    rng.setstate((3, tuple(words), value[2]))
    return rng


def _record_id(record):
    if type(record) is not dict or set(record) != {"id", "payload"}:
        raise ValueError("each record must contain id and opaque payload")
    identifier = record["id"]
    if type(identifier) is not str or not identifier.strip() or len(identifier.encode()) > 128:
        raise ValueError("record ID must contain 1..128 UTF-8 bytes")
    return identifier


def _records(records):
    if type(records) not in (tuple, list) or not 1 <= len(records) <= _MAX_RECORDS:
        raise ValueError("provide 1..1024 explicit training records")
    raw = canonical(records)
    if len(raw) > _MAX_DATASET_BYTES:
        raise ValueError("training records exceed 1 MiB")
    result = json.loads(raw)
    identifiers = [_record_id(record) for record in result]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("record IDs must be unique")
    return result


@dataclass(frozen=True)
class IndexedRecords:
    """A finite, ordered record source addressed by zero-based row position."""

    count: int
    read: Callable[[int], dict]
    read_batch: Callable[[tuple[int, ...]], list[dict] | tuple[dict, ...]] | None = None
    scan: Callable[[Callable[[int, dict], None]], None] | None = None


class _IndexedDataset:
    def __init__(self, records):
        _integer(records.count, 1, _MAX_RECORDS, "indexed record count")
        if not callable(records.read):
            raise ValueError("supply an explicit indexed record reader")
        if records.read_batch is not None and not callable(records.read_batch):
            raise ValueError("indexed batch reader must be callable")
        if records.scan is not None and not callable(records.scan):
            raise ValueError("indexed record scan must be callable")
        self._read = records.read
        self._read_batch = records.read_batch
        identity = hashlib.sha256(b"[")
        # The canonical training dataset is a single JSON array, including these delimiters.
        size = 2
        identifiers, row_pins = set(), []

        def visit(index, record):
            nonlocal size
            if type(index) is not int or index != len(row_pins) or index >= records.count:
                raise ValueError("indexed record scan must visit each position in order")
            # The wrapper preserves the same maximum depth as the eager array.
            raw = canonical([record])[1:-1]
            identifier = _record_id(record)
            if identifier in identifiers:
                raise ValueError("record IDs must be unique")
            identifiers.add(identifier)
            size += len(raw) + (index != 0)
            if size > _MAX_DATASET_BYTES:
                raise ValueError("training records exceed 1 MiB")
            if index:
                identity.update(b",")
            identity.update(raw)
            row_pins.append(hashlib.sha256(raw).digest())

        if records.scan is None:
            for index in range(records.count):
                visit(index, self._read(index))
        else:
            records.scan(visit)
            if len(row_pins) != records.count:
                raise ValueError("indexed record scan did not visit all records")
        identity.update(b"]")
        self._row_pins = tuple(row_pins)
        self.sha256 = identity.hexdigest()

    def __len__(self):
        return len(self._row_pins)

    def __getitem__(self, index):
        return self._verified(index, self._read(index))

    def batch(self, indices):
        if self._read_batch is None:
            return tuple(self[index] for index in indices)
        rows = self._read_batch(tuple(indices))
        if type(rows) not in (tuple, list) or len(rows) != len(indices):
            raise ValueError("indexed batch reader must return one record per sampled position")
        return tuple(self._verified(index, row) for index, row in zip(indices, rows, strict=True))

    def _verified(self, index, row):
        raw = canonical([row])[1:-1]
        if hashlib.sha256(raw).digest() != self._row_pins[index]:
            raise ValueError(f"indexed training record {index} differs from the verified dataset")
        return json.loads(raw)


def _state_fields():
    return {"parameters", "adam_m", "adam_v", "adam_step", "schedule_step", "micro_step",
            "pending_microbatches", "accum_gradient", "accum_weight", "accum_loss_sum",
            "sampler_epoch", "sampler_cursor", "sampler_order", "sampler_rng", "model_rng",
            "examples_seen", "objective_weight_seen", "loss_sum_seen"}


def validate_state(state, config, record_count, parameter_count):
    if type(state) is not dict or set(state) != _state_fields():
        raise ValueError("checkpoint must contain every declared training-state field")
    validate_config(config)
    _integer(record_count, 1, 1024, "record_count")
    _integer(parameter_count, 1, MAX_PARAMETERS, "parameter_count")
    for name in ("parameters", "adam_m", "adam_v", "accum_gradient"):
        _vector(state[name], parameter_count, name)
    if any(item < 0 for item in state["adam_v"]):
        raise ValueError("Adam second moments must be nonnegative")
    _integer(state["micro_step"], 0, config.total_updates * config.accumulation_steps, "micro_step")
    updates, pending = divmod(state["micro_step"], config.accumulation_steps)
    for name in ("adam_step", "schedule_step"):
        _integer(state[name], 0, config.total_updates, name)
        if state[name] != updates:
            raise ValueError("optimizer/schedule progress disagrees with micro-step count")
    if updates == 0 and (any(state["adam_m"]) or any(state["adam_v"])):
        raise ValueError("unstarted optimizer has nonzero moments")
    _integer(state["pending_microbatches"], 0, config.accumulation_steps - 1, "pending_microbatches")
    if state["pending_microbatches"] != pending:
        raise ValueError("partial accumulation progress mismatch")
    pending_weight = state["accum_weight"]
    _integer(pending_weight, pending, pending * _MAX_OBJECTIVE_COUNT, "pending objective count")
    for name in ("accum_loss_sum", "loss_sum_seen"):
        _real(state[name], name)
    if not pending and (state["accum_loss_sum"] != 0 or any(state["accum_gradient"])):
        raise ValueError("completed update retained an accumulation buffer")
    if updates == 0 and state["loss_sum_seen"] != state["accum_loss_sum"]:
        raise ValueError("pending and cumulative loss sums differ before the first update")
    order = state["sampler_order"]
    if (type(order) is not list or len(order) != record_count
            or any(type(item) is not int for item in order) or set(order) != set(range(record_count))):
        raise ValueError("sampler order must be a complete unique permutation")
    batches_per_epoch = (record_count + config.batch_size - 1) // config.batch_size
    completed_epochs, batch_offset = divmod(state["micro_step"], batches_per_epoch)
    expected_epoch = completed_epochs - (batch_offset == 0 and state["micro_step"] > 0)
    expected_cursor = record_count if batch_offset == 0 and state["micro_step"] else min(batch_offset * config.batch_size, record_count)
    _integer(state["sampler_epoch"], 0, config.total_updates * config.accumulation_steps, "sampler_epoch")
    _integer(state["sampler_cursor"], 0, record_count, "sampler_cursor")
    if state["sampler_epoch"] != expected_epoch or state["sampler_cursor"] != expected_cursor:
        raise ValueError("sampler epoch/cursor disagrees with completed batches")
    expected_seen = completed_epochs * record_count + min(batch_offset * config.batch_size, record_count)
    _integer(state["examples_seen"], 0, 1024 * config.total_updates * config.accumulation_steps, "examples_seen")
    if state["examples_seen"] != expected_seen:
        raise ValueError("sample accounting disagrees with sampler progress")
    total_weight = state["objective_weight_seen"]
    _integer(total_weight, 0, state["micro_step"] * _MAX_OBJECTIVE_COUNT, "objective_weight_seen")
    completed = state["micro_step"] - pending
    _integer(total_weight - pending_weight, completed, completed * _MAX_OBJECTIVE_COUNT, "completed objective count")
    _rng(state["sampler_rng"])
    if state["sampler_rng"][2] is not None:
        raise ValueError("sampler RNG cannot retain a Gaussian draw")
    _rng(state["model_rng"])


def _adaptive_change(rate, corrected_first, denominator):
    numerator = rate * corrected_first
    # Delay rounding only when the product loses normal float precision.
    if abs(numerator) < sys.float_info.min and rate and corrected_first and math.isfinite(denominator):
        return float(Fraction(rate) * Fraction(corrected_first) / Fraction(denominator))
    return numerator / denominator


def _adam(state, config, checkpoint_schema):
    step = state["adam_step"] + 1
    schedule = _legacy_learning_rate if checkpoint_schema == _LEGACY_CHECKPOINT_SCHEMA else learning_rate
    rate = schedule(config, step)
    gradient = [value / state["accum_weight"] for value in state["accum_gradient"]]
    try:
        squared_norm = math.fsum(value * value for value in gradient)
    except OverflowError:
        squared_norm = math.inf
    # Keep ordinary replay arithmetic and use the scaled norm at the float limits.
    if sys.float_info.min <= squared_norm < math.inf:
        norm = math.sqrt(squared_norm)
    else:
        norm = math.hypot(*gradient)
    _real(norm, "gradient norm")
    factor = min(1.0, config.clip_norm / norm) if norm else 1.0
    if factor < sys.float_info.min:
        gradient = [(value / norm) * config.clip_norm for value in gradient]
    else:
        gradient = [value * factor for value in gradient]
    m = [config.beta1 * previous + (1 - config.beta1) * value for previous, value in zip(state["adam_m"], gradient)]
    v = [config.beta2 * previous + (1 - config.beta2) * value * value for previous, value in zip(state["adam_v"], gradient)]
    first_correction = 1 - config.beta1**step
    second_correction = 1 - config.beta2**step
    updated = [parameter * (1 - rate * config.weight_decay)
               - _adaptive_change(rate, first / first_correction,
                                  math.sqrt(second / second_correction) + config.epsilon)
               for parameter, first, second in zip(state["parameters"], m, v)]
    for values in (updated, m, v):
        _vector(values, len(updated), "optimizer result")
    state.update(parameters=updated, adam_m=m, adam_v=v, adam_step=step, schedule_step=step,
                 accum_gradient=[0.0] * len(updated), accum_weight=0, accum_loss_sum=0.0,
                 pending_microbatches=0)
    return rate, norm


class Trainer:
    """No architecture dependency: a caller supplies the differentiable objective."""

    def __init__(self, initial_parameters, records, objective, *, config, context, sampler_rule=None):
        validate_config(config)
        if sampler_rule is not None and (type(sampler_rule) is not str or sampler_rule != _EPOCH_SAMPLER_RULE):
            raise ValueError("unknown sampler rule")
        if not callable(objective):
            raise ValueError("supply an explicit objective callback")
        initial = _initial_vector(initial_parameters)
        validate_context(context)
        caller = json.loads(canonical(context))
        if type(records) is IndexedRecords:
            self._records = _IndexedDataset(records)
            dataset_sha256 = self._records.sha256
        else:
            self._records = _records(records)
            dataset_sha256 = digest(self._records)
        self._checkpoint_schema = _CHECKPOINT_SCHEMA if sampler_rule is None else _EPOCH_CHECKPOINT_SCHEMA
        self._identity = {"caller": caller, "record_count": len(self._records),
                          "dataset_sha256": dataset_sha256, "initial_parameters_sha256": digest(initial),
                          "runtime": runtime_identity(), "schedule_rule": _SCHEDULE_RULE}
        self._config, self._objective = config, objective
        if sampler_rule is None:
            sampler, order = _initial_sampler(config.sampler_seed, len(self._records))
        else:
            self._identity["sampler_rule"] = sampler_rule
            sampler, order = _epoch_sampler(config.sampler_seed, len(self._records), 0)
        self._state = {"parameters": initial, "adam_m": [0.0] * len(initial), "adam_v": [0.0] * len(initial),
            "adam_step": 0, "schedule_step": 0, "micro_step": 0, "pending_microbatches": 0,
            "accum_gradient": [0.0] * len(initial), "accum_weight": 0, "accum_loss_sum": 0.0,
            "sampler_epoch": 0, "sampler_cursor": 0, "sampler_order": order,
            "sampler_rng": _rng_state(sampler), "model_rng": _rng_state(random.Random(config.model_seed)),
            "examples_seen": 0, "objective_weight_seen": 0, "loss_sum_seen": 0.0}

    @property
    def parameters(self):
        return tuple(self._state["parameters"])

    @property
    def identity_sha256(self):
        return digest(self._identity)

    @property
    def state(self):
        return copy.deepcopy(self._state)

    def checkpoint_bytes(self):
        return self._snapshot(self._state)

    def _snapshot(self, state):
        validate_state(state, self._config, len(self._records), len(state["parameters"]))
        raw = canonical({"schema": self._checkpoint_schema, "identity": self._identity,
                         "config": asdict(self._config), "state": state}) + b"\n"
        if len(raw) > MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint exceeds 8 MiB")
        return raw

    @classmethod
    def restore(cls, raw, *, expected_sha256, initial_parameters, records, objective, config, context):
        payload = inspect_checkpoint(raw, expected_sha256=expected_sha256)
        validate_config(config)
        validate_context(context)
        initial = _initial_vector(initial_parameters)
        if type(records) is IndexedRecords:
            count = records.count
            _integer(count, 1, _MAX_RECORDS, "indexed record count")
        elif type(records) in (tuple, list) and 1 <= len(records) <= _MAX_RECORDS:
            count = len(records)
        else:
            raise ValueError("provide 1..1024 explicit training records")

        # The dataset digest is the only run identity that requires reading the rows.
        identity = payload["identity"]
        known = {"caller": context, "record_count": count, "runtime": runtime_identity(),
                 "initial_parameters_sha256": digest(initial)}
        mismatch = "checkpoint model/tokenizer/data/configuration/runtime identity mismatch"
        if (canonical(payload["config"]) != canonical(asdict(config))
                or len(payload["state"]["parameters"]) != len(initial)
                or any(canonical(identity[name]) != canonical(value) for name, value in known.items())):
            raise ValueError(mismatch)

        state = payload["state"]
        sampler_rule = identity.get("sampler_rule")
        epoch = state["sampler_epoch"]
        if sampler_rule is not None or epoch == 0:
            if sampler_rule is None:
                sampler, order = _initial_sampler(config.sampler_seed, count)
                sampler_error = "first-epoch sampler state disagrees with the initial seed"
            else:
                sampler, order = _epoch_sampler(config.sampler_seed, count, epoch)
                sampler_error = "sampler state disagrees with its epoch seed"
            if state["sampler_order"] != order or state["sampler_rng"] != _rng_state(sampler):
                raise ValueError(sampler_error)
        if state["micro_step"] == 0 and state["model_rng"] != _rng_state(random.Random(config.model_seed)):
            raise ValueError("initial model RNG disagrees with the configured seed")

        options = {"config": config, "context": context}
        if sampler_rule is not None:
            options["sampler_rule"] = sampler_rule
        trainer = cls(initial_parameters, records, objective, **options)
        if payload["schema"] == _LEGACY_CHECKPOINT_SCHEMA:
            trainer._checkpoint_schema = _LEGACY_CHECKPOINT_SCHEMA
            del trainer._identity["schedule_rule"]
        if canonical(identity) != canonical(trainer._identity):
            raise ValueError(mismatch)
        validate_state(state, config, len(trainer._records), len(initial_parameters))
        trainer._state = copy.deepcopy(state)
        return trainer

    def step(self):
        """Commit all local state only after a finite, valid complete micro-step."""
        if self._state["micro_step"] >= self._config.total_updates * self._config.accumulation_steps:
            raise ValueError("configured optimization budget exhausted")
        state = copy.deepcopy(self._state)
        sampler, model_rng = _rng(state["sampler_rng"]), _rng(state["model_rng"])
        if state["sampler_cursor"] == len(self._records):
            state["sampler_epoch"] += 1
            state["sampler_cursor"] = 0
            if self._checkpoint_schema == _EPOCH_CHECKPOINT_SCHEMA:
                sampler, state["sampler_order"] = _epoch_sampler(
                    self._config.sampler_seed, len(self._records), state["sampler_epoch"])
            else:
                sampler.shuffle(state["sampler_order"])
        start = state["sampler_cursor"]
        indices = state["sampler_order"][start:start + self._config.batch_size]
        if type(self._records) is _IndexedDataset:
            batch = self._records.batch(indices)
        else:
            batch = tuple(copy.deepcopy(self._records[index]) for index in indices)
        batch_ids = [record["id"] for record in batch]
        result = self._objective(tuple(state["parameters"]), batch, model_rng)
        if type(result) is not ObjectiveResult:
            raise ValueError("objective must return ObjectiveResult")
        loss_sum = _real(result.loss_sum, "objective loss")
        _integer(result.count, 1, _MAX_OBJECTIVE_COUNT, "objective token count")
        gradient = _vector(result.gradient, len(self.parameters), "objective loss-sum gradient")
        state["accum_gradient"] = [math.fsum((old, new)) for old, new in zip(state["accum_gradient"], gradient)]
        state["accum_weight"] += result.count
        state["accum_loss_sum"] = math.fsum((state["accum_loss_sum"], loss_sum))
        state["pending_microbatches"] += 1
        state["micro_step"] += 1
        state["sampler_cursor"] += len(indices)
        state["examples_seen"] += len(indices)
        state["objective_weight_seen"] += result.count
        state["loss_sum_seen"] = math.fsum((state["loss_sum_seen"], loss_sum))
        rate = norm = None
        update_loss = None
        if state["pending_microbatches"] == self._config.accumulation_steps:
            update_loss = state["accum_loss_sum"] / state["accum_weight"]
            rate, norm = _adam(state, self._config, self._checkpoint_schema)
        state["sampler_rng"], state["model_rng"] = _rng_state(sampler), _rng_state(model_rng)
        validate_state(state, self._config, len(self._records), len(self.parameters))
        checkpoint = self._snapshot(state)
        trace = {"micro_step": state["micro_step"], "batch_ids": batch_ids,
                "sampler_epoch": state["sampler_epoch"], "sampler_cursor": state["sampler_cursor"],
                "loss_sum": loss_sum, "count": result.count, "loss": loss_sum / result.count,
                "optimizer_step": state["adam_step"], "learning_rate": rate,
                "update_loss": update_loss, "gradient_norm": norm,
                "parameters_sha256": digest(state["parameters"]),
                "optimizer_sha256": digest({name: state[name] for name in ("adam_m", "adam_v", "adam_step", "schedule_step")}),
                "sampler_rng_sha256": digest(state["sampler_rng"]), "model_rng_sha256": digest(state["model_rng"]),
                "checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest()}
        self._state = state
        return trace

    def advance(self, micro_steps):
        _integer(micro_steps, 0, self._config.total_updates * self._config.accumulation_steps, "micro_steps")
        if self._state["micro_step"] + micro_steps > self._config.total_updates * self._config.accumulation_steps:
            raise ValueError("requested advance exceeds optimization budget")
        return [self.step() for _ in range(micro_steps)]

    def export(self, serializer):
        """An explicitly selected backend owns the portable model format."""
        if not callable(serializer):
            raise ValueError("supply a trusted backend serializer")
        raw = serializer(self.parameters, self.identity_sha256,
                         hashlib.sha256(self.checkpoint_bytes()).hexdigest())
        if type(raw) is not bytes or len(raw) > MAX_CHECKPOINT_BYTES:
            raise ValueError("serializer must return bounded portable model bytes")
        return raw


def inspect_checkpoint(raw, *, expected_sha256):
    """Structural/content validation, without importing code named in the artifact."""
    if type(raw) is not bytes or len(raw) > MAX_CHECKPOINT_BYTES:
        raise ValueError("checkpoint must be bytes of at most 8 MiB")
    _sha(expected_sha256)
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("checkpoint content hash mismatch")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def invalid(_value):
        raise ValueError("nonfinite JSON constant")

    try:
        body = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=invalid)
        if type(body) is not dict or set(body) != {"schema", "identity", "config", "state"}:
            raise ValueError("expected a complete training checkpoint")
        schema = body["schema"]
        if schema not in (_LEGACY_CHECKPOINT_SCHEMA, _CHECKPOINT_SCHEMA, _EPOCH_CHECKPOINT_SCHEMA):
            raise ValueError("expected training-checkpoint/v1, v2, or v3")
        identity_fields = {"caller", "record_count", "dataset_sha256", "initial_parameters_sha256", "runtime"}
        if schema != _LEGACY_CHECKPOINT_SCHEMA:
            identity_fields.add("schedule_rule")
        if schema == _EPOCH_CHECKPOINT_SCHEMA:
            identity_fields.add("sampler_rule")
        identity = body["identity"]
        if (type(identity) is not dict or set(identity) != identity_fields
                or type(identity["caller"]) is not dict or len(canonical(identity["caller"])) > 16384
                or type(identity["runtime"]) is not dict or set(identity["runtime"]) != set(runtime_identity())):
            raise ValueError("invalid checkpoint run identities")
        if schema != _LEGACY_CHECKPOINT_SCHEMA and identity["schedule_rule"] != _SCHEDULE_RULE:
            raise ValueError("invalid checkpoint schedule rule")
        if schema == _EPOCH_CHECKPOINT_SCHEMA and identity["sampler_rule"] != _EPOCH_SAMPLER_RULE:
            raise ValueError("invalid checkpoint sampler rule")
        validate_context(identity["caller"])
        for name in ("dataset_sha256", "initial_parameters_sha256"):
            _sha(identity[name])
        if type(body["config"]) is not dict or set(body["config"]) != set(asdict(RunConfig())):
            raise ValueError("complete run configuration required")
        config = RunConfig(**body["config"])
        parameters = body["state"]["parameters"]
        validate_state(body["state"], config, identity["record_count"], len(parameters))
        if body["state"]["adam_step"] == 0 and digest(parameters) != identity["initial_parameters_sha256"]:
            raise ValueError("weights changed before the first optimizer update")
        canonical(body)
        return body
    except (UnicodeError, TypeError, KeyError, OverflowError, RecursionError) as error:
        raise ValueError("invalid checkpoint JSON/state") from error


def write_new(path, raw):
    """Publish complete bytes exclusively; never replace an existing checkpoint."""
    path = Path(path)
    if type(raw) is not bytes or len(raw) > MAX_CHECKPOINT_BYTES:
        raise ValueError("bounded bytes required")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".training-write-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return hashlib.sha256(raw).hexdigest()
