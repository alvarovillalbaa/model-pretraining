# Model architecture contract

Last updated: 2026-12-30

The local token decoder implements the bounded subset in
[reference-model.md](../references/reference-model.md). A separate
[continuous regression family](../references/regression-attention.md)
defines scalar prediction and its own weight format. Broader backend
interfaces remain requirements.

- Configuration identifies the model family/version, layer dimensions, attention,
  normalization, positional encoding, vocabulary/tokenizer compatibility and
  supported context/cache behavior.
- Construction accepts explicit initialization and seeds or an exact permitted
  weight reference. It must not silently fetch weights.
- Forward and generation operations document inputs, outputs, masks, cache state,
  precision/device constraints and deterministic-mode limits.
- Weight import/export validates names, shapes, types, format and architecture
  compatibility; it does not restore optimizer or data-loader state.
- Consumers can supply external training loops, inference runtimes and probes.

[Five model sizes](family.md) · [Model discovery and prior art](decision-model.md) · [AI Lab research program](https://github.com/alvarovillalbaa/ai-lab/blob/main/docs/research/training-factory/README.md)

## First implementation and acceptance

- [x] Implement one tiny dense decoder model with a documented configuration.
- [x] Verify shapes, causal masking, numerical behavior and prefix-recompute cache equivalence.
- [x] Check per-position logits and lazy greedy generation with a [request-local KV decoder](../references/kv-decoding.md).
- [x] Prove seeded construction and a bounded CPU forward/generation example.
- [x] Round-trip weights/config and load them from a separately installed consumer.

### 300M reference acceptance

- [ ] Implement the lab-300m dense reference with a documented configuration.
- [ ] Verify shapes, causal masking, numerical behavior and cache equivalence.
- [ ] Prove seeded construction and a bounded CPU forward/generation example.
- [ ] Round-trip weights/config and load them from a separately installed consumer.
- [ ] Select optional backend dependencies explicitly before adding other families.

Eight focused component tests passed in a hash-locked source export, including
all-coordinate finite differences and malformed weight rejection. A01's three
trainer-free source consumers load actual trained weights. The separately
installed consumer gate passed with an architecture-only environment; see the
versioned study (local Lab record `docs/results/2026/11-17/training-resume.md`).

No training loss/optimizer service, serving endpoint, artifact storage engine or
mandatory Lab import belongs here. Backend conversion must preserve its observed
compatibility limits. The first implementation may choose one format; it must
not claim compatibility with every runtime.
