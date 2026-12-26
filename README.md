# model-training

<!-- project-family:start -->
> **Project family:** [AI Research Lab](https://github.com/alvarovillalbaa#ai-research-lab) · **Area:** Model pretraining
<!-- project-family:end -->

Last updated: 2026-12-26

Train and adapt models from explicit data/model inputs, locally or through external execution backends.

**Status: planned.** This repository currently contains specifications and an implementation backlog. It has no executable engine or installable package.

[From-scratch training stages](docs/specs/from-scratch.md) · [AI Lab research program](https://github.com/alvarovillalbaa/ai-lab/blob/main/docs/research/program.md)

## Independent use

Read [the component specification](docs/specs/README.md) and choose its first bounded implementation task. No runtime dependency or installation is required to use the specification.

## Ownership

Random initialization from an explicit architecture, base pretraining, optimizer and
data-stream checkpointing, resume checks, sample generation and base export.
[model-architectures](https://github.com/alvarovillalbaa/model-architectures) owns model math.
[model-posttraining](https://github.com/alvarovillalbaa/model-posttraining) owns adaptation.
The inherited blueprint and backlog preserve source history. The [current program](https://github.com/alvarovillalbaa/model-pretraining/blob/main/docs/specs/from-scratch.md) supersedes their model sizes and responsibilities.

Outside this component: Standalone RL environment definitions, GPU scheduling, dataset preparation, or generic eval scoring.

## Compose

Use independently, or register a pinned version in [Lab](https://github.com/alvarovillalbaa/ai-lab). A dependency on Lab is never required. Libraries connect through declared dependencies or explicit artifact/job interfaces.

[Specification and next work](docs/specs/README.md) · [Extraction provenance](docs/sources/lab-provenance.json)

MIT applies to the code and authored documentation in this repository. External datasets, model weights, provider services, and third-party projects retain their own terms.
