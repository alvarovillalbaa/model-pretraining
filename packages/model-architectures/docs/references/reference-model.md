# Bounded CPU reference model

Last updated: 2026-11-21

The local 0.1.0 candidate implements `two-layer-causal/v1` using Python floats:
token and position embeddings, two single-head softmax attention layers with
tanh residuals, and a dense vocabulary head. There is no normalization or
external framework. `evaluate` returns summed next-token loss, target count and
analytic gradients for every flat parameter. The caller supplies explicit
positions, visibility and loss edges. `forward` uses ordinary causal visibility.

The loss separates one maximum logit from the other shifted exponentials.
It uses `log1p` to preserve positive losses when the sum of the other terms
rounds away next to one. When that maximum is the target, its gradient
uses the same non-target mass directly.
[Worked two-token calculation](theory.md#preserve-small-losses-for-confident-predictions)

The shared attention kernel recovers a finite scaled score when products or
their unscaled sum overflow. [Worked cancellation and scaling examples](theory.md#keep-finite-scaled-attention-scores)

Matrix multiplication also retries entries whose floating-point products or
sum overflow. The result must fit before the next operation, such as bias
addition or a residual update.
[Worked value projection](theory.md#keep-finite-matrix-entries-after-cancellation)

When an attention weight rounds to `1.0`, the score gradient recovers the
dominant coordinate from the other coordinates' sum.
[Worked attention derivative](theory.md#keep-the-gradient-of-a-dominant-attention-score)

`make_parameters` requires explicit dimensions and a seed. `generate` is greedy,
breaks ties by lowest token ID, includes a selected EOS token and respects the
context bound. `cached_forward` stores immutable prefix tokens and the parameter
identity, then recomputes the prefix. This is a correctness reference with no KV
cache speed claim; changed weights/configuration reject a stale cache.
The separate [`KVDecoder` and `iter_generate`](kv-decoding.md) APIs cache
per-layer key/value vectors during inference with the same portable weights.

## Vocabulary and parameter count

The CPU reference accepts vocabulary sizes from 2 to 327, contexts from 1 to
128 and dimensions from 1 to 16. The vocabulary ceiling covers 256 byte IDs,
seven reserved markers and 64 merge IDs. For vocabulary size `V`, context
`p` and dimension `d`, the flat parameter count is
`2Vd + pd + 8d² + V`. The input embedding and output head each contribute
`Vd`, and the head bias contributes `V`. At dimension three each extra
vocabulary entry adds seven parameters. The largest allowed model has
14,887 parameters, and the tested portable roundtrip fits the 1 MiB format.

`serialize_model` and `load_model` exchange `tiny-causal-weights/v1`, bounded to
1 MiB. The consumer independently supplies the expected raw artifact SHA-256,
tokenizer revision/raw-artifact SHA-256 and optionally exact model config.
Duplicate keys, nonfinite parameters, wrong native types, shape/config changes
and unknown fields are rejected. Optional checkpoint/run lineage is paired;
the export contains no optimizer, sampler or RNG state. A hash identifies bytes
and does not authenticate the caller's provenance assertion.

Run [the standalone example](../../examples/roundtrip.py) with an explicitly
selected installation. The console and `python -m model_architectures` accept
`--model`, `--sha256`, `--tokenizer-sha256`, `--tokenizer-revision`, `--prompt`
and `--max-new-tokens`; neither downloads models.

Eight unit/adversarial tests cover hand-derived zero-weight loss derivatives,
all 58 finite-difference coordinates of a minimal model, causal isolation,
cache/full equality, serialization, generation and malformed input. Lab's
A01 source study (local Lab record `docs/results/2026/11-17/training-resume.md`)
trains 344 parameters and verifies three trainer-free consumers. Installed
acceptance passed in an architecture-only environment, including actual trained
model loading and equal console/module generation. This does not establish external-runtime compatibility,
language quality, GPU behavior or a published release.

Three vocabulary extension tests cover the highest valid ID, the analytic
uniform-head loss and gradient, and a portable roundtrip at the dimension
limits. Lab's tokenizer learning comparison (local Lab record `docs/results/2026/11-19/tokenizer-learning.md`)
checks the extension through actual trained weights and a trainer-free
installed consumer. The archived A01 sources reproduce the original
range, and seeded models at vocabulary sizes 8 and 256 match the current
implementation byte for byte in the compatibility check.

The math was derived from the preserved A04 instrument without changing that
historical fixture; [exact provenance](../sources/a01-reference.json) records
the source and derived hashes. Runtime code never imports Lab or a sibling repo.
