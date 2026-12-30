# CPU optimization and complete resume

Last updated: 2026-12-02

The local 0.1.0 candidate is a dependency-free callback trainer. Construct
`Trainer(initial_parameters, records, objective, config=RunConfig(...), context=...)`.
Records have distinct `id` and JSON `payload` fields. The objective receives
parameters, a copied batch and a dedicated model RNG, returning
`ObjectiveResult(loss_sum, count, gradient)`. Loss and gradient are sums; the
trainer divides accumulated gradients by the total target count once, clips the
global norm, then applies bias-corrected AdamW and warmup/linear decay.
The update reports the pre-clip norm. A finite norm remains usable when its
square would overflow or underflow. A norm that itself cannot be represented
as a finite float rejects the step before it commits.
[Worked global clipping examples](theory.md#clip-the-mean-gradient-without-changing-its-direction)

AdamW evaluates the complete adaptive change before rounding when multiplying
the learning rate by the bias-corrected first moment would yield a subnormal
or zero from nonzero operands. This rule applies to fresh and resumed updates
with the existing checkpoint schemas. Reproducing the prior result for an
update in this range requires the original optimizer source revision.
[Worked AdamW example](theory.md#keep-a-representable-adamw-update-through-underflow)

The callback must calculate the loss and gradient at its own precision.
For one supervised token, the optimizer's update loss equals the callback's
loss sum and the first Adam moment is `(1 - beta1)` times the gradient if
clipping is inactive. Lab checks this handoff with a very confident token
prediction and an independent decimal calculation.
Packed token loss check (local Lab record `docs/results/2026/11-20/confident-token-loss.md`)

An objective whose reported scalar loss rounds to zero can still supply a
representable derivative. The Bernoulli handoff checks that this derivative
survives a checkpoint made mid-accumulation and reaches both AdamW moments
on the next update. Worked checkpoint example (local Lab record `docs/results/2026/11-25/saturated-bernoulli-gradient.md`)

The objective must keep all mutable state in the supplied parameters/model RNG.
Hidden framework RNGs, mutable closures and worker processes are outside the
contract. The caller explicitly selects backend code/configuration, full
tokenizer identity and input metadata in `context`. These are caller assertions,
not attestation or automatic verification of arbitrary callbacks.

`step` commits a complete validated microstep atomically. `advance` returns its
ordered trace. Each step's `batch_ids` comes from the verified sampled rows
before the objective receives its private copies. The IDs preserve sample
selection across objective-local edits to those copies.
[Worked sample and trace example](theory.md#trace-the-records-selected-by-the-sampler)

`checkpoint_bytes` emits a versioned record including
parameters, both Adam moments and step, scheduler progress, microstep and pending
accumulation count/gradient/weight/loss, sampler epoch/cursor/permutation/RNG,
model RNG and cumulative example/target/loss counters. Checkpoints include exact
initialization, record, context, config and Python/platform runtime identities.

`Trainer.restore` requires independent initial parameters, records, objective,
config/context and an expected raw checkpoint SHA-256. It rejects mismatched
identities, missing/extra state fields, malformed RNG, inconsistent progress,
nonfinite values, duplicate JSON keys and unknown schemas. There are no silent
defaults for omitted state. Checkpoints are limited to 8 MiB, parameters to
65,536 and records to 1,024/1 MiB. JSON values also have depth/type bounds.

Structural inspection rejects an effective all-zero state in either RNG.
It also rejects a Gaussian cache on the sampler, which only shuffles rows.
The model RNG can carry a cached Gaussian from the objective. The same
checks run before the trainer commits a microstep.
[Worked RNG example](theory.md#keep-the-random-stream-alive-across-a-restart)

Each objective call returns a count from 1 through 1,000,000. Checkpoint
validation checks the pending count against the number of pending microbatches
and the remaining count against the number of microbatches already applied
by the optimizer. Before the first update, pending and cumulative loss sums
must equal each other because both cover the same calls. These checks run
before restore opens a dataset.
[Count partition example](theory.md#separate-pending-and-completed-objective-counts) · Indexed restore check (local Lab record `docs/results/2026/11-20/checkpoint-objective-counts.md`)

`export(serializer)` calls an explicitly selected backend serializer with model
parameters and run/checkpoint lineage. The resulting portable model must be
consumable without this optimizer. `write_new` publishes through a same-directory
temporary file and exclusive link without overwriting an existing destination.
`model-pretraining --checkpoint FILE --sha256 HEX` and
`python -m model_pretraining` inspect structure only; their output explicitly
sets `compatible_restore_checked: false`. Inspection never loads backend code
named inside a checkpoint.

The [independent quadratic example](../../examples/quadratic.py) needs no model
library. Fifteen component tests and the
A01 causal-model source study (local Lab record `docs/results/2026/11-17/training-resume.md`)
passed, including interruption inside accumulation and delayed sampler-RNG
divergence. Separate local-wheel acceptance passed with a trainer-only environment,
combined actual training and an independent architecture-only model consumer.
The measured runtime is CPython 3.11.16 on Darwin with Python float64;
cross-version/platform equivalence, distributed workers, mixed precision,
Torch/TorchData, GPU execution and general model quality are unverified.

## Learning-rate schedule and checkpoint versions

Fresh runs default to `training-checkpoint/v2` and bind `weighted-linear/v2`
in their run identity. The schedule uses the peak and final rates as its
interpolation endpoints and rounds once. `learning_rate(config, update)`
returns the rate for this schedule. The scheduler advances only when an
optimizer update consumes the full accumulation window.
[Derivation and worked optimizer step](theory.md#interpolate-the-learning-rate-endpoints)

The CLI can inspect all three checkpoint versions. Restoring a
`training-checkpoint/v1` run selects its original warmup and decay arithmetic
and writes further checkpoints in v1. This keeps the original run identity.
To reproduce the remaining trace and checkpoint bytes, use the same runtime,
caller context, data and optimizer arithmetic. New runs have a distinct identity
even with identical inputs. To apply the new schedule to those inputs, start a
new run. Missing or unexpected schedule identities reject during inspection.
Local source and wheel verification (local Lab record `docs/results/2026/11-20/training-schedule-replay.md`)

## Select per-epoch sampler verification

For a new run, pass the rule explicitly to `Trainer`.

```python
trainer = Trainer(initial, records, objective, config=config, context=context,
                  sampler_rule="epoch-seeded-shuffle/v1")
```

This run writes `training-checkpoint/v3`. Its identity binds the sampler
rule and the same `weighted-linear/v2` schedule. It starts each epoch with
the ordered row positions and shuffles them using the seed derived for that
epoch. The changed order is part of the experiment identity. Restore chooses
the rule recorded by the checkpoint schema.

The trainer reconstructs the saved epoch's permutation and post-shuffle
RNG state before opening the dataset. The seed derivation takes the epoch
number directly, so it needs one shuffle regardless of how many earlier
epochs completed. Structural checkpoint inspection checks the schema and
state shape. Compatible restore establishes seed consistency on the matching
runtime. Late v1 and v2 checkpoints carry the state of a continuing random
stream and rely on the caller's saved checkpoint digest.
[Worked sampler derivation](theory.md#derive-the-shuffle-for-any-epoch) · Real-shard verification (local Lab record `docs/results/2026/11-25/epoch-sampler-restore.md`)

## Check compatibility before opening the dataset

A checkpoint hash answers whether the reader received the intended bytes.
Restore also compares the caller context, configuration, runtime, initial
weights, parameter dimension and declared row count. Those checks precede
any indexed read or scan. For epoch zero, restore also recomputes the sampler
permutation and post-shuffle RNG state from the pinned seed and row count.
V3 checks those values at every epoch using the per-epoch seed rule.
At microstep zero it compares the model RNG with the configured model seed.
After these checks pass, restore verifies the complete ordered dataset digest
before accepting the saved optimizer state.
[Why the initial seed fixes the first epoch](theory.md#the-first-shuffle-fixes-the-first-epoch)

For a file-backed source, defer its layout open to the `IndexedRecords.scan`
callback. Constructing the callback can then name a layout without reading
it. Lab's runnable example rejects a wrong layout identity and an impossible
pending objective count before reading any layout bytes.
Worked indexed restore (local Lab record `docs/results/2026/11-25/indexed-training-scan.md`)

For example, the same three documents may fit in either three small shards
or one large shard. Their ordered training rows can hash identically. When
the caller binds the physical manifest digest into the run context, a
checkpoint for the small shards rejects the large-shard context before
opening its manifest. With the original context, restore reads each shard
and rebuilds the dataset identity. A successful read restores any pending
gradient accumulation along with the other saved state.
Lab restore checks (local Lab record `docs/results/2026/11-20/checkpoint-restore-preflight.md`)

## Indexed training records

`IndexedRecords(count, read)` accepts a bounded finite dataset with one
zero-based callback per record. Each callback returns the same `id` and opaque
JSON `payload` accepted by the eager trainer. Construction and compatible
restore read every record in order to validate IDs, bounds and data identity.
The retained data state consists of the row digests.

For two canonical records `A` and `B`, eager and indexed identity both hash
the bytes `[` + `A` + `,` + `B` + `]`. The indexed trainer feeds those pieces
to SHA-256 in order and saves a separate digest for each row. A sampler order
of `[1, 0]` then requests `B` followed by `A`. The digest still describes
the original dataset order. A failed fetch or a different row fails before
the objective runs and before sampler, gradient or optimizer state advances.

An eager checkpoint can restore against an indexed source, and vice versa,
when the canonical rows and the rest of the run identity match. A caller can
bind a shard manifest digest in the context when physical layout matters.
The existing 1,024-record and 1 MiB canonical dataset limits apply. This is
bounded indexed access with a complete initial pass and a checkpointed
permutation. Larger-than-memory and distributed training need separate
contracts and resource measurements.
Lab comparison and pending-accumulation restore (local Lab record `docs/results/2026/11-20/indexed-token-training.md`)

Dataset representation affects both startup and sampled-step costs. Eager
training holds the decoded rows in memory after setup. Indexed training holds
their hashes and fetches the sampled rows again. When comparing total time
for a fixed run, add setup time to the measured training interval. If the
per-step cost is approximately constant, an estimate for `n` steps is
`setup + n × step`. The actual cost can depend on the sampled positions,
shard widths and cache state, so measure setup and training separately.
Matched wall time and Python allocation measurements (local Lab record `docs/results/2026/11-20/indexed-token-cost.md`)

### Fetch a sampled batch through one callback

Use `IndexedRecords(count, read, read_batch=...)` when the storage reader can
share work across sampled rows. On each microstep, the callback receives a
tuple of logical positions in sampler order, including the short batch at the
end of an epoch. Return a list or tuple with one row per position in that order.
The trainer verifies every returned row against the digest established through
`read` during construction or restore. A missing, reordered or changed row
aborts the microstep before the objective runs or owned state advances.

The optional callback changes how a batch is fetched. Dataset identity still
hashes the ordered canonical rows, and the checkpoint uses the same format.
Eager, indexed and batched indexed readers can resume the same checkpoint when
those rows and all other run identities agree. Matched batch verification (local Lab record `docs/results/2026/11-20/indexed-token-batch.md`)

### Build row identity during dataset verification

`IndexedRecords` also accepts `scan=...`. During construction and restore,
the trainer calls `scan(visit)`. The scanner must synchronously call
`visit(position, row)` exactly once for every position from `0` through
`count − 1`, in order. The trainer validates IDs, JSON bounds, order and
count and builds the same canonical dataset digest and per-row pins.
The scanner owns any physical validation. A scanner error or a missing,
duplicate, extra or reordered position aborts the startup or restore.

The scanner can feed rows to the trainer as it checks and decodes a pinned
source. The training path later verifies `read` or `read_batch` against those
same pins. Restoring runs the scan again and compares the rebuilt identity
with the checkpoint. Single-pass startup and restore (local Lab record `docs/results/2026/11-20/indexed-token-scan.md`)

An upstream scanner can verify tokenization before projecting training
rows. For example, a Model Data indexed reader can call the pinned
encoder during its shard scan and compare the exact token sequence.
The trainer then binds the projected rows to the checkpoint identity.
Tokenizer-to-trainer example (local Lab record `docs/results/2026/11-20/token-shard-encoding-verification.md`)
