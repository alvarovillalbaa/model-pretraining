# model-architectures

<!-- project-family:start -->
> **Project family:** [AI Research Lab](https://github.com/alvarovillalbaa#ai-research-lab) · **Area:** Model architectures
<!-- project-family:end -->

Last updated: 2026-12-30

Model definitions and weight compatibility that arbitrary trainers and inference
consumers can use independently.

The [December reference](docs/references/december-family.md) counts all five designs
and streams a full 300,459,008-coordinate CPU forward from a fixed initialization.
[Bounded generation](docs/references/december-generation.md) adds greedy and
seeded sampling, token restrictions and stop conditions for this CPU decoder.
An [opt-in differentiable graph](docs/references/december-family.md#differentiable-graph)
uses a caller-supplied PyTorch module and the same tied parameters.
The [FP32 export and range reader](docs/references/weight-tiles.md)
separate inference weights from trainer state and verify each tile.
The [decision contract](docs/references/typed-decisions.md) adds an analytic
duration control and independent question routing. A [fitted gain gate](docs/references/typed-decisions.md#fit-a-refinement-gate)
uses signed out-of-fold observations to select a second read. These local modules are
separate from the earlier small-model studies below.

**Status: local CPU reference candidate.** The dependency-free Python package
implements two single-head causal attention layers with analytic gradients,
seeded initialization, greedy generation and portable weights. Source tests and
Lab's A01 training/resume study and separate local-wheel/fresh-install acceptance passed;
selected composition revisions and release state remain unchanged.

See [the executable contract](docs/references/reference-model.md),
[standalone example](examples/roundtrip.py), and the
A01 result (local Lab record `docs/results/2026/11-17/training-resume.md`).
For CPU inference, [incremental KV decoding](docs/references/kv-decoding.md)
keeps the keys and values of the current request and exposes a lazy greedy iterator.
The same decoder supports [shared-prefix batch generation](docs/references/kv-decoding.md#share-an-exact-prefix-within-one-batch)
with an independent suffix and output budget for each prompt.

The local vocabulary extension accepts up to 327 entries, covering the
entire bounded byte-BPE tokenizer range. The reference-model contract
derives the additional parameter cost and records the compatibility checks.

The [continuous regression attention module](docs/references/regression-attention.md)
adds a scalar-output family with linear or softmax attention, analytic
gradients, and its own portable weights. In the Lab workspace,
the in-context regression study (local Lab record `docs/results/2026/11-19/in-context-regression.md`)
trains matched variants and exercises the trainer-free handoff.

[Five model sizes](docs/specs/family.md) · [Model discovery and prior art](docs/specs/decision-model.md) · [AI Lab research program](https://github.com/alvarovillalbaa/ai-lab/blob/main/docs/research/training-factory/README.md)

## Independent consumer and contract

Read [causal attention and model acceptance](docs/references/theory.md) for
the math, a two-token example, and checks for the first planned model family.

A consumer supplies a versioned architecture/configuration and initialization or
compatible weights. The local reference library constructs the model and exposes
forward, generation and cache behavior with documented shapes, precision and
weight-format compatibility. A consumer need not install a pretraining trainer.

[Specification and acceptance](docs/specs/README.md) ·
[Model-family blueprint](docs/specs/blueprint.md) ·
[Source lineage](docs/provenance/lineage.json)

Model-pretraining owns optimization, data iteration, training-state resume and
base-model export orchestration. Model-posttraining owns adaptation. Model-serving
owns runtime adapters and endpoint lifecycle. ML-foundations retains educational
classical ML work; a 300M reference trainer can consume this library as a reference example.

Architecture internals remain together: attention, normalization, position
encoding, MLP and model sizes are not separate repositories. Lab can assemble
compatible releases but is never required by this product.

MIT covers authored code and documentation. External weights, code and datasets
retain their terms. Evidence covers the declared Python float64 reference model;
GPU kernels, persistent cache reuse across calls, broader families and model
quality are unverified.

[References](REFERENCES.md) · [Sources](SOURCES.md) · [Evidence limits](GAPS.md)
