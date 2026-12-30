# model-pretraining

<!-- project-family:start -->
> **Project family:** [AI Research Lab](https://github.com/alvarovillalbaa#ai-research-lab) · **Area:** Model pretraining
<!-- project-family:end -->

Last updated: 2026-12-30

Train base language models and continue pretraining from explicit architecture, data, and tokenizer inputs.

The [300M reference checks](docs/references/december-reference.md) resolve the
December schedules, validate the full tensor inventory and implement the
packed objective. The historical CPU optimizer below has a smaller parameter
limit and cannot execute the 300M schedules.

The [explicit response-mask check](docs/references/response-loss.md) reads
a fixed external fixture by path and checks each next-token contribution.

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

[From-scratch training stages](docs/specs/from-scratch.md) · [AI Lab research program](https://github.com/alvarovillalbaa/ai-lab/blob/main/docs/research/training-factory/README.md)

## Models and training

The [model-architectures](packages/model-architectures/README.md) package area holds the [five model shapes](packages/model-architectures/docs/specs/family.md) and [decision experiment](packages/model-architectures/docs/specs/decision-model.md). Keep weights and forward passes usable by other trainers and inference clients. The root trainer owns optimization, state and restart. Local reference code covers both areas. The 300M training run remains open.

[2027 implementation plan](docs/roadmap/2027.md) · [Import revisions and original pull requests](docs/roadmap/imports.json)

The import records preserve the main tree and the later documentation review tree. The latter is the proposed package snapshot. Compare its Git tree ID with `git rev-parse HEAD:packages/NAME` at the migration revision. History and old revision links remain in the original repository. Review any later changes there before retiring its write path.

## Independent use

A researcher building or continuing a base model can use this toolkit without installing a post-training, serving, or evaluation service. Its portable model export can be adapted by any compatible post-training tool.

## Start here

Read [next-token loss, resume, and acceptance](docs/references/theory.md) for
the mathematical objective and the evidence a first local trainer must supply.

Read [the specification](docs/specs/README.md),
[implementation blueprint](docs/specs/blueprint.md), and
[scoped backlog](docs/specs/backlog.md). The specification is usable without a
runtime installation. See the [executable contract](docs/references/replay.md),
[independent quadratic example](examples/quadratic.py), and
A01 source result (local Lab record `docs/results/2026/11-17/training-resume.md`) for the
implemented subset and remaining acceptance gate.

Lab's continuous regression experiment (local Lab record `docs/results/2026/11-19/in-context-regression.md`)
exercises the same objective callback with scalar targets and matched
batch sequences. The trainer's loss-sum and normalization contract
also applies to one supervised query per record.

## Ownership

This component owns random initialization from an explicit architecture,
from-scratch and continued pretraining, local loss and generation checks,
optimizer and data-stream checkpointing, resume checks, and portable base-model export.
The [current program](docs/specs/from-scratch.md) supersedes the model sizes
and responsibilities in the inherited blueprint and backlog.

[model-architectures](packages/model-architectures/README.md) owns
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

[Source history and relocation map](SOURCES.md) explains the split.
MIT covers authored code and documentation. Third-party models, data, tools,
and services retain their own terms. The observed result is a tiny authored CPU
fixture; scaled training, external frameworks, GPU/provider execution and
general language quality remain unverified.

[References](REFERENCES.md) · [Sources](SOURCES.md) · [Evidence limits](GAPS.md)
