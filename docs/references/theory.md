# Next-token learning and complete training state

Last updated: 2026-12-02

The examples explain the bounded CPU trainer, including its loss calculation,
gradient reduction, learning-rate schedule, and checkpoint state. The
probability examples are analytical. The [specification](../specs/README.md)
records the implementation scope and links the local training evidence.

## Predict the next token, using only its prefix

A causal language model assigns probabilities `p_theta(x_t | x_<t)` to the next
token. For `n` supervised positions, the token-mean negative log likelihood is:

```text
L(theta) = -(1/n) * sum_t log p_theta(x_t | x_<t)
```

Logits become probabilities with softmax. The logarithm here is natural, so the
loss unit is nats per supervised token. Training aligns each input prefix with
its next-token target; an off-by-one target shift can produce a plausible loss
while training a different task. Causal masking prevents target leakage through
future positions. See the decoder and output-softmax construction in
[Attention Is All You Need](https://arxiv.org/html/1706.03762v7).

## Worked loss and aggregation example

If a model assigns target probabilities 0.5 and 0.25 to two supervised tokens:

```text
mean loss = (-log(0.5) - log(0.25)) / 2 = 1.03972077 nats/token
perplexity = exp(mean loss) = sqrt(8) = 2.82842712
```

Perplexity is only comparable under matching tokenization and evaluation policy.
When combining batches, sum token losses and divide by total supervised tokens;
averaging unequal-length batch means weights short batches too heavily. Exclude
padding according to the declared mask, and define what happens if no supervised
tokens remain. None of these calculations demonstrates held-out generalization.

## Clip the mean gradient without changing its direction

Add the microbatch loss-sum gradients and divide by the total target count to
obtain the mean gradient `g`. With a global clip limit `C`, AdamW receives
`g` when its Euclidean norm is within `C`. Otherwise it receives
`C * (g / ||g||)`. Every component is rescaled together, so the direction
of the mean gradient is preserved before AdamW updates its moments.
[Gradient norm clipping in recurrent training](https://arxiv.org/abs/1211.5063)

For `g = (3e200, -4e200)`, the norm is `5e200`. With `C = 1`, the clipped
gradient is `(0.6, -0.8)`. Squaring either component first exceeds the
floating-point range. A scaled norm uses relative magnitudes, such as
`(0.75, -1)`, and multiplies the norm of those numbers by `4e200`. The
trainer uses `math.hypot` when the sum of squares overflows or drops below
the normal floating-point range. When the clip factor itself is that small,
it normalizes each component before multiplying by the limit.
[Python's Euclidean norm](https://docs.python.org/3.11/library/math.html#math.hypot)

Likewise, `(3e-200, -4e-200)` has a nonzero norm even though its squared
components round to zero. With `C = 1e-200`, the two components passed to
AdamW are `6e-201` and `-8e-201`. A finite trace still requires the norm
itself to fit in a float. Try the trainer's authored large- and small-gradient
cases alongside the pinned token-shard restart (local Lab record `docs/results/2026/11-20/pretraining-gradient-range.md`).

A loss callback can also recover a finite logit before handing its
gradient to the trainer. The Bernoulli fixture checks the resulting loss,
mean gradient, Adam moments, and checkpoint resume from a partial
accumulation window.
Worked callback handoff (local Lab record `docs/results/2026/11-25/bernoulli-logit-cancellation.md`)

## Keep a representable AdamW update through underflow

For each coordinate, AdamW subtracts the adaptive change
`η × m̂ / (sqrt(v̂) + ε)` from the weight after decoupled weight decay.
Here `η` is the scheduled rate, `m̂` and `v̂` are the bias-corrected
first and second moments, and `ε` keeps the denominator positive.

On the first update, take `η = 2⁻⁶⁰⁰`, `g = 2⁻⁵⁰⁰`,
`β₁ = β₂ = 0.5`, and `ε = g`. Bias correction gives `m̂ = g` and
`v̂ = g²`, so the denominator is `2g`. The change is `η/2 = 2⁻⁶⁰¹`.
Binary64's smallest positive value is `2⁻¹⁰⁷⁴`. Rounding the intermediate
numerator `ηg = 2⁻¹¹⁰⁰` gives zero and loses the entire update.

The trainer uses the existing multiply-then-divide path when the numerator
rounds to a normal float. When nonzero operands yield a zero or subnormal
numerator, it forms the ratio of the binary64 operands as an exact rational
and rounds the resulting change once. The rounded change can be normal,
subnormal, or zero. Try `η = 3 × 2⁻¹⁰⁷⁴` with the same gradient and epsilon.
The exact change is halfway between `2⁻¹⁰⁷⁴` and `2 × 2⁻¹⁰⁷⁴`, so ties-to-even
selects `2 × 2⁻¹⁰⁷⁴`.

Dividing first can also lose the result. With `m̂ = 2⁻¹⁰⁷⁴`, a denominator
of `3/4`, and `η = 1/2`, either order of the two rounded operations gives
zero. The exact change is two thirds of the smallest subnormal and rounds
to that subnormal. This guard operates after computing the moments and the
denominator. Their rounding, decoupled weight decay, and the final subtraction
still follow the trainer's float arithmetic.
[Owner regressions](../../tests/unit/test_replay.py)

## A checkpoint is more than portable weights

An inference consumer needs compatible weights, architecture configuration, and
tokenizer references. Resuming the same training trajectory also needs optimizer
state, step/schedule state, random-generator state, and data-order/iterator state;
the selected runtime may add precision/scaler or accumulation state.

For example, Adam updates depend on running first/second gradient moments and a
step counter, as specified in
[Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).
Restoring weights while resetting those moments changes the next update. A
different data cursor changes the next batch even when weights and seeds match.
Document the exact supported resume boundary instead of calling every weight
reload a resumed experiment.

## The first shuffle fixes the first epoch

A sampler starts with the logical row positions in order, then shuffles
them using its own seeded RNG. Every batch slices that same permutation.
The objective receives a separate model RNG, so evaluating or accumulating
a batch leaves the sampler's RNG at the state reached by the first shuffle.
This holds through the short final batch. The next call to `step` starts
the next epoch and consumes more sampler draws.

For example, suppose the first shuffle puts the rows in order `[0, 2, 1]`
with batch size one. After one microbatch, the cursor points at position 1
and the next row is 2. The order `[0, 1, 2]` contains the exact same rows
and is a valid permutation, but it schedules row 1 instead. The dataset
digest and cursor checks alone accept both. A restore in epoch zero
reruns the single shuffle on the compatible runtime and compares both
the order and RNG state before any dataset read. Later epochs carry their
saved permutation and RNG under the caller's checkpoint pin.
Indexed shard regression (local Lab record `docs/results/2026/11-20/first-epoch-sampler-restore.md`)

## Derive the shuffle for any epoch

A continuing sampler starts each shuffle from the previous RNG state and
permutation. To reproduce epoch `e` from the run seed alone, a reader would
have to repeat every shuffle through epoch `e`. With `n` rows, that
requires work proportional to `(e + 1)n`.

The per-epoch rule hashes the compact JSON array
`["epoch-seeded-shuffle/v1", run_seed, epoch]` with SHA-256. The digest,
interpreted as a big-endian integer, seeds a fresh Python `Random` on the
recorded runtime. Shuffle `[0, 1, …, n−1]` once. Restore can compare the
permutation and the post-shuffle RNG state using work proportional to `n`.
The objective still receives its own saved model RNG.

For seed 17, three rows, and epoch 1, the permutation on the tested
runtime is `[2, 1, 0]`. After one row, the next verified row is position 1.
The edited permutation `[2, 0, 1]` has the same length, elements and cursor.
It would select position 0. Reconstructing the epoch's order distinguishes
the two before the shard containing either row is opened.
[Trainer option and restore contract](replay.md#select-per-epoch-sampler-verification)

### Trace the records selected by the sampler

Suppose the sampler requests positions `[2, 0]` and the verified rows are
`doc-C` and `doc-A`. The callback receives private copies of the two rows.
It can use a local label such as `first-example` while adapting a row for
its objective. The step trace still records `['doc-C', 'doc-A']` in the
order in which the sampler selected them. A consumer can join these IDs
to the shard manifest and check the sampled reads.

The trace measures which verified rows the trainer supplied. The selected
objective defines how their payloads contribute to the loss and gradient.
The checkpoint preserves the sampler and numeric training state so the next
step uses the same sample after restore.
Lab sample and restart verification (local Lab record `docs/results/2026/11-21/training-trace-record-identity.md`)

### Keep the random stream alive across a restart

CPython's Mersenne Twister stores 624 words and a cursor. At the next
refresh, only the high bit of the first word and the other 623 words
contribute to the recurrence. If all those bits are zero, refresh
produces only zeros. The cursor and a cached Gaussian can affect the
next call but supply no bits to the recurrence.
[CPython refresh implementation](https://github.com/python/cpython/blob/v3.14.7/Modules/_randommodule.c#L1707-L1750)

In the Lab fixture, each objective call draws once and doubles its
loss sum and gradient when the draw is at least `0.5`. After four
calls with seed `29`, the fifth draw is about `0.5103`. A repinned
checkpoint that starts from the zero state would draw `0.0` and leave
that contribution unscaled, even with the same weights and rows.
The trainer now rejects that state before it opens the manifest or
reads a shard. A genuine restart reproduces both draws and the final
checkpoint.
Stochastic shard replay (local Lab record `docs/results/2026/11-21/pretraining-checkpoint-rng.md`)

Before any objective call, restore can recreate the full model RNG state
from `model_seed`. Later calls can consume different kinds and numbers
of draws, so their valid saved states are tied to the caller's selected
checkpoint digest. A Gaussian cache from the model objective is part of
that state. The sampler never generates Gaussians.

## Separate pending and completed objective counts

Let `m` be the number of finished microsteps, `p` the number still pending
in the current accumulation window, `W` the total objective count and `w`
the pending objective count. With each microbatch count between `1` and
`C = 1,000,000`, the two parts must satisfy these bounds.

```text
p <= w <= p C
m - p <= W - w <= (m - p) C
```

For example, after three microsteps with one pending, `W = 48` and `w = 47`
leave only one supervised target across two completed microbatches. That
state is impossible. It would also divide the same saved gradient sum and
next microbatch contribution by an inflated target count. The aggregate
total alone allows this distribution. Restore checks both parts before
reading indexed data. Before any update, the pending loss sum also equals
the cumulative loss sum because their histories coincide.
Lab indexed checkpoint example (local Lab record `docs/results/2026/11-20/checkpoint-objective-counts.md`)

`objective_weight_seen` is cumulative across a resume. It includes work in
the pending accumulation buffer because those microsteps already ran and
their contributions are saved. Restoring a checkpoint at 48 targets and
reaching 96 means the retained run advanced by 48 targets. An extra
microstep executed after that checkpoint can be repeated after restore.
The retained-run meter counts one contribution from that step. Counting
executed work gives two contributions.
Worked checkpoint accounting (local Lab record `docs/results/2026/11-20/checkpoint-usage-budget.md`)

## Interpolate the learning-rate endpoints

Let `b` be the peak rate, `r` the final-to-peak ratio, `u` the optimizer
update index, `W` the number of warmup updates, and `T` the total number
of updates. During warmup the rate is `b * u / W`. After warmup the
schedule takes a weighted mean of `b` and `b * r`.

```text
remaining = T - u
elapsed   = u - W
rate      = b * (remaining + elapsed * r) / (T - W)
```

The weights sum to the fixed decay length `T - W`. At `u = T`, the
peak rate has zero weight and the final rate has full weight. With
`W = 0` the decay starts immediately. A ratio of one gives a constant
rate after warmup, and a ratio of zero gives a zero final rate.

The original formula used `1 - progress * (1 - r)` as the multiplier.
For `r = 1e-20`, binary64 rounds `1 - r` to one. At the last update,
where progress is one, the original formula returns zero. A new run
evaluates the weighted formula as a fraction of the represented inputs
and converts the result to a float once. This preserves a final rate of
`5e-21` when `b = 0.5`. A result below half the smallest positive
subnormal still rounds to zero.

For a one-parameter example, take `p = 0.5`, gradient `1`, Adam
coefficients `beta1 = beta2 = 0`, `epsilon = 1`, and no weight decay.
Each update subtracts half its learning rate. With warmup rate `1`,
the first update produces `p = 0`. A final rate of `1e-20` then produces
`p = -5e-21`. The original arithmetic leaves the parameter at zero.
[Checkpoint compatibility and exact replay](replay.md#learning-rate-schedule-and-checkpoint-versions)

## Acceptance for a bounded CPU trainer

The first implementation should use permitted authored/tiny local inputs and an
explicit architecture/tokenizer implementation, without an implicit download.
Its suite should include:

- The independent two-probability loss above, target shifting, mask alignment,
  token-weighted aggregation, and explicit zero-supervision behavior.
- A tiny deterministic update with the expected parameter direction or a
  numerical-gradient reference, plus rejection of non-finite state.
- An uninterrupted run compared with save/restart at the supported boundary:
  next batch, step, optimizer state, loss, and weights must agree within the
  runtime's declared determinism/tolerance limits.
- Visible rejection of incompatible architecture, tokenizer, data, optimizer,
  or checkpoint metadata instead of silently starting a new experiment.
- Portable export/reload by a separate consumer that does not need trainer
  optimizer state; retain parent/data/code/environment identities and hashes.

Use held-out inputs frozen separately from training and tuning. Lower training
loss is a local software/study observation, not evidence of broad capability or
safety. Exact replay on one runtime does not guarantee cross-device bit equality,
and estimates of resource use must stay separate from observed time and billing.
