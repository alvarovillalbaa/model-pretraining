# Exact whole-document exposure

[DenseSampler](../../src/model_pretraining/dense_sampler.py) supplies the
external sampler for [DenseSteps](dense-step.md). The caller supplies
the [validated reference schedule](december-reference.md), a `RunConfig`
and an ordered training-only stream of `(record_id, token_tuple)` pairs.
Use the independently verified data release SHA-256 for both components.
Verify permissions, split isolation, source diversity, tokenizer and
deduplication before supplying this stream. Uniqueness here means a record
ID is selected at most once. Different IDs can still have equal content.

## Plan before updating

Each document includes its final EOS. Inputs must contain 2 through
`sequence_length` unsigned 16-bit integers, a single EOS at the end and
no padding. Each ID must be unique, nonblank and at most 256 UTF-8 bytes.
The inventory holds compact token bytes and identifiers in memory. It
accepts up to 1,048,576 records and twice the requested token exposure.
Account for Python container overhead separately. The pilot alone requires
256 MiB of raw selected token bytes, outside graph and optimizer memory.

```python
from model_pretraining import RunConfig
from model_pretraining.dense_sampler import DenseSampler

config = RunConfig(batch_size=2, accumulation_steps=8, total_updates=128,
                   sampler_seed=17, model_seed=29)
options = dict(dataset_sha256=release_pin, schedule=schedule, config=config,
               eos_id=3, pad_id=4)
sampler = DenseSampler(documents, **options)
batch = sampler.peek()
assert len(batch.rows) == 16
assert batch.update == 1
assert sampler.completed_updates == 0
```

The constructor checks all requested batches before exposing the first.
It groups documents by length and orders each bucket by the SHA-256 of
the seed and input position, encoded as two little-endian 64-bit integers.
For each row, reserve enough room for at least one complete document in
each remaining row. Prefer a single document at the largest permitted
length, then one near an equal share. Otherwise a bounded subset-sum
calculation chooses the nearest reachable share, breaking ties upwards.
Every selection consumes distinct IDs. Right padding fills spare slots.
The plan reports unselected records and surplus tokens separately.

This deterministic rule does no global backtracking. It can reject an
inventory with another feasible partition. A rejection means the selected
rule could not pack that release. It never silently crops a document,
cycles data or counts padding toward exposure. Review the selected data
mix, especially when surplus documents have different lengths.

## Commit and restore

`peek()` returns the pending batch without advancing. Its digest equals
`digest(rows)` in DenseSteps. For an authorized update, supply
`batch.rows` and `expected_batch_sha256=batch.batch_sha256` to the adapter.
Only after success, use the returned receipt as follows.

```python
sampler.commit(update=receipt["update"], batch_sha256=receipt["batch_sha256"])
```

Repeated, stale or mismatched commits fail. At a scheduled boundary retain
`state = sampler.checkpoint()` and its independent `sampler.sampler_sha256`.
Pass that pin and `sampler.next_batch_sha256` to `DenseSteps.checkpoint`.
The writer must persist sampler state with the corresponding graph and
optimizer tensors. A failed or uncertain update requires reconciliation
before any further work. The sampler cannot observe an external job.

```python
restored = DenseSampler.restore(original_documents, checkpoint=state,
                                expected_sha256=boundary["sampler_sha256"], **options)
assert restored.completed_updates == boundary["update"]
assert restored.next_batch_sha256 == boundary["next_batch_sha256"]
```

Restore reconstructs the plan and verifies the config, both seeds, schedule,
special IDs, release pin, the exact ordered input including surplus, selected
document order, token and document cursors and next batch. Each source record
hash frame has the UTF-8 ID length and token count as little-endian uint16,
then ID bytes and little-endian uint16 tokens. The order hash streams compact
JSON arrays of per-row IDs with one newline per update. At exhaustion the
next-batch pin covers an explicit end marker and the sampler identity.
`peek()` then raises `StopIteration`.

## Software checks

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -p test_dense_sampler.py -v
```

The [checks](../../tests/unit/test_dense_sampler.py) use 2,048 authored
512-token documents for 128 batches of 8,192 non-padding tokens. There
are 1,048,576 input tokens and 1,046,528 scored edges. The replay starts
at batch 65 and compares the complete suffix. Another layout uses fifteen
512-token documents and four 128-token documents per update across 17 rows.
That gives 8,173 targets and 512 padding slots per update. The pilot schedule
is checked against insufficient input. No full pilot corpus, physical model,
optimizer update, training checkpoint or quality result is covered.
