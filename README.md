# model-pretraining

<!-- project-family:start -->
> **Project family:** [AI Research Lab](https://github.com/alvarovillalbaa#ai-research-lab) · **Area:** Model pretraining
<!-- project-family:end -->

Last updated: 2026-12-26

Train base language models and continue pretraining from explicit architecture, data, and tokenizer inputs.

**Status: planned.** This repository contains the product boundary, target
interfaces, inherited requirements, and a scoped implementation backlog. It has
no executable engine or installable package.

[From-scratch training stages](docs/specs/from-scratch.md) · [AI Lab research program](https://github.com/alvarovillalbaa/ai-lab/blob/main/docs/research/training-factory/README.md)

## Independent use

A researcher building or continuing a base model can use this toolkit without installing a post-training, serving, or evaluation service. Its portable model export can be adapted by any compatible post-training tool.

## Start here

Read [the specification](docs/specs/README.md),
[implementation blueprint](docs/specs/blueprint.md), and
[scoped backlog](docs/specs/backlog.md). The specification is usable without a
runtime installation; implementation acceptance is still future work.

## Ownership

This component owns random initialization from an explicit architecture,
from-scratch and continued pretraining, local loss and generation checks,
optimizer and data-stream checkpointing, resume checks, and portable base-model export.
The [current program](docs/specs/from-scratch.md) supersedes the model sizes
and responsibilities in the inherited blueprint and backlog.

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

[Source history and relocation map](SOURCES.md) explains the split.
MIT covers authored code and documentation. Third-party models, data, tools,
and services retain their own terms. No source recovery, paid job, provider
acceptance, or scientific result is established by these specifications.

[References](REFERENCES.md) · [Sources](SOURCES.md) · [Evidence limits](GAPS.md)
