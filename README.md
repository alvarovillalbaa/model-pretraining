# model-pretraining

Last updated: 2026-12-26

Train base language models and continue pretraining from explicit architecture, data, and tokenizer inputs.

The [300M reference checks](docs/references/december-reference.md) resolve the
December schedules, validate the full tensor inventory and implement the
packed objective. The historical CPU optimizer below has a smaller parameter
limit and cannot execute the 300M schedules.

The [FP32 update adapter](docs/references/dense-step.md) accepts a separately
provided 300M graph, tensor runtime, scheduled batch and checkpoint writer.
The [interval driver](docs/references/dense-step.md#run-one-checkpoint-interval)
coordinates the sampler, update observations, evaluation and restart pins.
Local checks use graph shapes, isolated operators and an instrumented
update double for scheduling. Full 300M optimizer execution remains unverified.

The [dense batch sampler](docs/references/dense-sampler.md) plans exact
whole-document exposure from a pinned training release. It exposes the
next batch and restart pins required by the update adapter. Its replay
check covers the full smoke schedule with synthetic token IDs only.

The [FP32 checkpoint writer and reader](docs/references/dense-checkpoint.md)
store the matching sampler, update boundary, weights and AdamW state in one
byte-limited file. Storage checks use tiny authored tensors only.

**Status: local CPU training/resume candidate.** A dependency-free Python package
implements weighted gradient accumulation, clipping, AdamW, a learning-rate
schedule, shuffled data iteration and complete checkpoint restore. The caller
supplies model math and export serialization explicitly. Fifteen focused source
tests and Lab's actual causal-model training study passed. Separate local-wheel
acceptance passed in trainer-only, architecture-only and combined environments;
selected revisions and release state remain unchanged.

The same checkpoint contract supports [indexed training records](docs/references/replay.md#indexed-training-records)
with verification before each sampled row reaches the objective.
The [count partition example](docs/references/theory.md#separate-pending-and-completed-objective-counts)
shows how restore checks the saved denominator before opening those records.
The [RNG example](docs/references/theory.md#keep-the-random-stream-alive-across-a-restart)
shows how restore protects stochastic objectives when a checkpoint is reopened.
For a new run that needs sampler verification in every epoch, select
`sampler_rule="epoch-seeded-shuffle/v1"`.
[Per-epoch sampler and checkpoint format](docs/references/replay.md#select-per-epoch-sampler-verification)

## Independent consumer

A researcher building or continuing a base model can use this toolkit without installing a post-training, serving, or evaluation service. Its portable model export can be adapted by any compatible post-training tool.

## Start here

Read [next-token loss, resume, and acceptance](docs/references/theory.md) for
the mathematical objective and the evidence a first local trainer must supply.

Read [the specification](docs/specs/README.md),
[implementation blueprint](docs/specs/blueprint.md), and
[scoped backlog](docs/specs/backlog.md). The specification is usable without a
runtime installation. See the [executable contract](docs/references/replay.md),
[independent quadratic example](examples/quadratic.py), and
[A01 source result](../lab/docs/results/2026/11-17/training-resume.md) for the
implemented subset and remaining acceptance gate.

Lab's [continuous regression experiment](../lab/docs/results/2026/11-19/in-context-regression.md)
exercises the same objective callback with scalar targets and matched
batch sequences. The trainer's loss-sum and normalization contract
also applies to one supervised query per record.

## Ownership

This component owns from-scratch pretraining,
continued pretraining/cooldown, local training loss and generation checks,
resumable training state, and portable base-model export orchestration.

[model-architectures](https://github.com/alvarovillalbaa/model-architectures) owns
reusable model definitions, forward/generation/cache behavior and weight-format
compatibility. This trainer can select that library or an external implementation.

[model-posttraining](https://github.com/alvarovillalbaa/model-posttraining) owns
SFT, preference optimization, and reward-based adaptation of an existing model.
Serving lifecycle and workload benchmarking have separate owners. Model-data
and tokenizer tooling provide explicit input artifacts; this trainer does not
own corpus curation or tokenizer research.

The repository continues the history originally named model-training; its
canonical name is model-pretraining.

## Composition and terms

Lab may assemble pinned releases of this component; this component never
requires Lab or a sibling checkout. Exchanges use explicit versioned artifact
or endpoint references. Optional adapters must declare their own dependencies.

[Source history and relocation map](docs/sources/README.md) explains the split.
MIT covers authored code and documentation. Third-party models, data, tools,
and services retain their own terms. The observed result is a tiny authored CPU
fixture; scaled training, external frameworks, GPU/provider execution and
general language quality remain unverified.
