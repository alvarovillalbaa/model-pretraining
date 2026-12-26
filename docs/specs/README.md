# model-training specification

Last updated: 2026-12-26

Status: planned. All runtime capabilities below remain planned.

[From-scratch training stages](from-scratch.md) · [AI Lab research program](https://github.com/alvarovillalbaa/ai-lab/blob/main/docs/research/program.md)

## Responsibility

Random initialization from an explicit architecture, base pretraining, optimizer and
data-stream checkpointing, resume checks, sample generation and base export.
[model-architectures](https://github.com/alvarovillalbaa/model-architectures) owns model math.
[model-posttraining](https://github.com/alvarovillalbaa/model-posttraining) owns adaptation.
The inherited blueprint and backlog preserve source history. The [current program](https://github.com/alvarovillalbaa/model-pretraining/blob/main/docs/specs/from-scratch.md) supersedes their model sizes and responsibilities.

## First next work

- [ ] Build the 300M reference path with checkpoint/resume and deterministic generation.
- [ ] Keep data and execution backends explicit optional inputs.
- [ ] Use nanochat and autoresearch as separately pinned implementations/references; preserve upstream identity.

## Interfaces and composition

Specify the smallest public API against the first real consumer before implementing it. Use explicit inputs, artifacts, versions, and dependency declarations. A planned interface is not an implementation.

[Inherited blueprint](blueprint.md) preserves the relevant original design sections. Provider claims, dates, estimates, and unimplemented features there are historical requirements, not new measurements.

[Inherited backlog](backlog.md) records the original planning status; use the implementation status above for the current boundary.

## Acceptance

The first implementation must install/run independently, declare dependencies, include a useful example and focused behavior checks, and record remaining limitations. Do not mark this project implemented solely because the documentation exists.
