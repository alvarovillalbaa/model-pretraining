# Model pretraining specification

Last updated: 2026-12-30

Status: local callback-based CPU candidate. The bounded current API and
checkpoint format are documented in [replay.md](../references/replay.md).
The [300M interval driver](../references/dense-step.md#run-one-checkpoint-interval)
coordinates full-size batch selection and optimizer boundaries. Its local
verification separates schedule replay from a real training run.

[From-scratch training stages](from-scratch.md) · [AI Lab research program](https://github.com/alvarovillalbaa/ai-lab/blob/main/docs/research/training-factory/README.md)

## Purpose and consumer

Build a base language model from a declared architecture and frozen data, or
continue pretraining from an explicitly supplied compatible checkpoint. Neither
post-training nor serving is required to use the trainer.

## Target interface

- A pretraining request supplies the architecture/init policy; immutable train
  and held-out manifest references; tokenizer identity/hash; optimizer,
  schedule, seed, precision and resource configuration; checkpoint/output
  destinations; and the selected execution adapter.
- Architecture configuration/forward/cache and portable weight compatibility
  belong to model-architectures or an external selected library. The trainer
  owns optimization/data iteration and complete training-state resume semantics.
- A resume request adds an exact checkpoint reference and its training-state
  identity. It must reject incompatible architecture, tokenizer, data, or
  optimizer-state changes rather than silently start a different experiment.
- A run emits observed training metrics and status, resumable checkpoints, and
  a portable model export with weights/config/tokenizer references and hashes.
  The portable export does not require the optimizer state to be consumed.
- Evaluation is an optional external consumer of frozen model exports. A local
  loss/generation check does not become a capability or safety benchmark.

The candidate exposes `Trainer`, `RunConfig`, `ObjectiveResult`, and a
checkpoint-inspection CLI. Fresh runs write `training-checkpoint/v2` by
default. Selecting the per-epoch sampler writes `training-checkpoint/v3`,
which binds its sampler rule. Existing v1 and v2 checkpoints restore and
continue with their recorded schedule and sampler behavior.
The candidate requires no architecture package and loads no artifact-supplied
code. Lab selects an explicit external model callback and portable serializer.
[Checkpoint versions](../references/replay.md#learning-rate-schedule-and-checkpoint-versions) · [Per-epoch sampler](../references/replay.md#select-per-epoch-sampler-verification)

The [current program](from-scratch.md) defines the 300M reference path with
checkpoint/resume and deterministic generation. Keep data and execution
backends explicit. Pin nanochat and autoresearch separately and preserve
upstream identity. The inherited blueprint and backlog preserve source history.

## Prerequisites and scope

Use a tiny authorized local corpus and a declared tokenizer before scaling.
The first implementation must select one model/export format and one local
execution path, pin its environment, and record resource limits. A CPU toy
path is acceptable; remote GPU access and paid runs retain the owner's gates.

SFT, DPO/IPO/KTO/ORPO, reward-based post-training, deployment, and inference
benchmark methodology are outside this owner. Training data curation and
tokenizer training are upstream capabilities, not hidden side effects.

## Next work and acceptance

Follow [the scoped backlog](backlog.md). A first accepted implementation must
run with its own declared environment, produce a useful local result, resume a
checkpoint, and export a model that a separately installed consumer can load.
Record the data/tokenizer/code/environment identities, seeds, failures, and
observed time/cost coverage. Unknown cost remains unknown.

The A01 source study (local Lab record `docs/results/2026/11-17/training-resume.md`)
passed 30 process-restart equivalence cases, 18 effective omitted-state controls
and three complete-tokenizer rejection controls. Independent source consumers
loaded actual trained exports. The later two-wheel/three-environment acceptance
also passed, including actual installed training and a trainer-free consumer.

[Blueprint](blueprint.md) · [Original source and relocation](../../SOURCES.md)
