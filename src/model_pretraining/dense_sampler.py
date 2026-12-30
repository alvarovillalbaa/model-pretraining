"""Single-pass exposure planning for the two fixed 300M schedules."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from hashlib import sha256
import struct

from .dense_step import prepare_batch
from .reference import MANIFEST_SHA256, _SCHEDULES, packed_targets
from .replay import RunConfig, _integer, _sha, canonical, digest, validate_config


@dataclass(frozen=True)
class DenseBatch:
    update: int
    rows: tuple[tuple[int, ...], ...]
    document_ids: tuple[str, ...]
    batch_sha256: str
    targets: int


def _validate(schedule, config):
    validate_config(config)
    if type(schedule) is not dict:
        raise ValueError("expected a resolved reference schedule")
    _sha(schedule.get("recipe_sha256"))
    for updates, budget, width, save, evaluate in _SCHEDULES.values():
        expected = {
            "schema": "model-pretraining.reference-schedule/v1",
            "recipe_sha256": schedule["recipe_sha256"], "model_manifest_sha256": MANIFEST_SHA256,
            "parameters": 300459008, "updates": updates, "global_batch_tokens": budget,
            "sequence_length": width, "tokens_target": updates * budget,
            "checkpoint_steps": list(range(save, updates + 1, save)),
            "evaluation_steps": list(range(evaluate, updates + 1, evaluate)) if evaluate else [],
        }
        if canonical(schedule) == canonical(expected) and config.total_updates == updates:
            rows = config.batch_size * config.accumulation_steps
            if not rows * 2 <= budget <= rows * width:
                raise ValueError("row count cannot supply the exact non-padding budget")
            return expected, rows
    raise ValueError("schedule or update count differs from the 300M reference")


def _inventory(documents, width, target, eos_id, pad_id):
    stream = sha256()
    seen, names, data, tokens = set(), [], [], 0
    for name, ids in documents:
        if type(name) is not str or not name.strip() or len(name.encode()) > 256 or name in seen:
            raise ValueError("each training document needs a distinct nonempty ID")
        if type(ids) is not tuple or not 2 <= len(ids) <= width:
            raise ValueError("a complete training document must fit one row")
        if (ids[-1] != eos_id or eos_id in ids[:-1] or pad_id in ids
                or any(type(i) is not int or not 0 <= i < 65536 for i in ids)):
            raise ValueError("expected valid content then exactly one EOS, without padding")
        tokens += len(ids)
        if tokens > 2 * target or len(names) >= 1_048_576:
            raise ValueError("input exceeds the bounded in-memory sampler inventory")
        payload = struct.pack(f"<{len(ids)}H", *ids)
        raw = name.encode()
        stream.update(struct.pack("<HH", len(raw), len(ids)))
        stream.update(raw)
        stream.update(payload)
        seen.add(name)
        names.append(name)
        data.append(payload)
    if tokens < target:
        raise ValueError(f"insufficient non-padding exposure: {tokens} available, {target} required")
    return names, data, tokens, stream.hexdigest()


def _choose(groups, budget, rows, width):
    """Prefer a whole full row, then seek a bounded subset near an even share."""
    low = max(2, budget - (rows - 1) * width)
    high = min(width, budget - (rows - 1) * 2)
    aim = (budget + rows - 1) // rows
    if high in groups:
        return [high]
    if aim in groups:
        return [aim]
    # Binary decomposition handles repeated lengths with O(width) bitsets.
    reachable, mask = 1, (1 << (high + 1)) - 1
    trace = []
    for size in sorted(groups, reverse=True):
        remaining = min(len(groups[size]), high // size)
        power = 1
        while remaining:
            take = min(power, remaining)
            trace.append((reachable, size, take))
            reachable |= (reachable << (size * take)) & mask
            remaining -= take
            power *= 2
        if reachable & (1 << aim):
            break
    allowed = reachable & ~((1 << low) - 1)
    if not allowed:
        raise ValueError("no exact whole-document packing under the sampler rule")
    below = (allowed & ((1 << (aim + 1)) - 1)).bit_length() - 1
    above = allowed >> aim
    best = aim + (above & -above).bit_length() - 1 if above else None
    if best is None or below >= low and aim - below < best - aim:
        best = below
    selected = []
    for before, size, take in reversed(trace):
        if not before & (1 << best):
            selected.extend([size] * take)
            best -= size * take
    return selected


def _pack(data, schedule, rows, seed):
    groups = defaultdict(list)
    for index, payload in enumerate(data):
        groups[len(payload) // 2].append(index)
    # The rank depends on position and seed, never on a Python RNG implementation.
    for indices in groups.values():
        indices.sort(key=lambda i: sha256(struct.pack("<QQ", seed, i)).digest(), reverse=True)
    batches = []
    for _ in range(schedule["updates"]):
        remaining = schedule["global_batch_tokens"]
        batch = []
        for slots in range(rows, 0, -1):
            selected = _choose(groups, remaining, slots, schedule["sequence_length"])
            indices = []
            for size in selected:
                indices.append(groups[size].pop())
                if not groups[size]:
                    del groups[size]
                remaining -= size
            batch.append(tuple(indices))
        if remaining:
            raise ValueError("incomplete non-padding budget")
        batches.append(tuple(batch))
    return batches


class DenseSampler:
    """Peek the next batch without consuming it. Commit only after its update succeeds."""

    def __init__(self, documents: Iterable[tuple[str, tuple[int, ...]]], *,
                 dataset_sha256: str, schedule: dict, config: RunConfig, eos_id: int, pad_id: int):
        _sha(dataset_sha256)
        self._schedule, rows = _validate(schedule, config)
        packed_targets([pad_id], eos_id=eos_id, pad_id=pad_id)
        self._eos, self._pad = eos_id, pad_id
        target = self._schedule["tokens_target"]
        self._names, self._data, available, source = _inventory(
            documents, self._schedule["sequence_length"], target, eos_id, pad_id)
        if len(self._names) < rows * config.total_updates:
            raise ValueError("insufficient complete documents for the requested row count")
        self._batches = _pack(self._data, self._schedule, rows, config.sampler_seed)
        order = sha256()
        self._counts = [0]
        for batch in self._batches:
            order.update(canonical([[self._names[i] for i in members] for members in batch]))
            order.update(b"\n")
            self._counts.append(self._counts[-1] + sum(map(len, batch)))
        identity = digest({
            "schema": "model-pretraining.dense-sampler/v1", "schedule": self._schedule,
            "config": asdict(config), "dataset_sha256": dataset_sha256, "eos_id": eos_id,
            "pad_id": pad_id, "source_sha256": source, "order_sha256": order.hexdigest(),
        })
        self._report = {
            "schema": "model-pretraining.dense-sampler/v1", "identity_sha256": identity,
            "dataset_sha256": dataset_sha256, "source_sha256": source, "order_sha256": order.hexdigest(),
            "documents": len(self._names), "available_tokens": available, "selected_tokens": target,
            "selected_documents": self._counts[-1], "surplus_tokens": available - target,
            "surplus_documents": len(self._names) - self._counts[-1], "rows_per_update": rows,
            "padding_tokens": rows * config.total_updates * self._schedule["sequence_length"] - target,
            "targets": target - self._counts[-1], "updates": config.total_updates,
            "batch_size": config.batch_size, "accumulation_steps": config.accumulation_steps,
            "sampler_seed": config.sampler_seed, "model_seed": config.model_seed,
        }
        self._completed = 0
        self._pending = None

    @property
    def report(self):
        return self._report.copy()

    @property
    def completed_updates(self):
        return self._completed

    @property
    def exhausted(self):
        return self._completed == len(self._batches)

    def peek(self) -> DenseBatch:
        if self.exhausted:
            raise StopIteration("reference exposure exhausted")
        if self._pending is None:
            rows, names = [], []
            for members in self._batches[self._completed]:
                payload = b"".join(self._data[i] for i in members)
                count = len(payload) // 2
                ids = struct.unpack(f"<{count}H", payload)
                rows.append(ids + (self._pad,) * (self._schedule["sequence_length"] - count))
                names.extend(self._names[i] for i in members)
            _, targets = prepare_batch(rows, self._schedule, eos_id=self._eos, pad_id=self._pad)
            self._pending = DenseBatch(self._completed + 1, tuple(rows), tuple(names), digest(rows), targets)
        return self._pending

    def commit(self, *, update: int, batch_sha256: str):
        _sha(batch_sha256)
        if (not self._pending or type(update) is not int or update != self._pending.update
                or batch_sha256 != self._pending.batch_sha256):
            raise ValueError("receipt differs from the pending batch")
        self._completed += 1
        self._pending = None

    @property
    def next_batch_sha256(self):
        if self.exhausted:
            return digest({"exhausted": True, "identity_sha256": self._report["identity_sha256"]})
        return self.peek().batch_sha256

    def checkpoint(self):
        return {
            "schema": "model-pretraining.dense-sampler-state/v1",
            "identity_sha256": self._report["identity_sha256"], "update": self._completed,
            "token_cursor": self._completed * self._schedule["global_batch_tokens"],
            "document_cursor": self._counts[self._completed],
            "next_batch_sha256": self.next_batch_sha256,
            "next_documents_sha256": digest(()) if self.exhausted else digest(self.peek().document_ids),
        }

    @property
    def sampler_sha256(self):
        return digest(self.checkpoint())

    @classmethod
    def restore(cls, documents, *, checkpoint, expected_sha256, **options):
        """Rebuild the order from the original release, then check every cursor and pin."""
        _sha(expected_sha256)
        if type(checkpoint) is not dict or digest(checkpoint) != expected_sha256:
            raise ValueError("sampler checkpoint digest mismatch")
        validate_config(options["config"])
        _integer(checkpoint.get("update"), 0, options["config"].total_updates, "update")
        sampler = cls(documents, **options)
        sampler._completed = checkpoint["update"]
        if sampler.sampler_sha256 != expected_sha256:
            raise ValueError("sampler identity, cursor or next batch differs")
        return sampler
