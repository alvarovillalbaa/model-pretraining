# Causal attention and model compatibility

Last updated: 2026-11-21

The local CPU reference implements a tiny causal decoder. This note explains
its attention and token-loss arithmetic and identifies checks that apply to
future implementations. [Executable contract](reference-model.md) · [Model family blueprint](../specs/blueprint.md)

## The model's contract starts with shapes

Let `B` be batch size, `T` sequence length, `d` hidden width, and `V` vocabulary
size. Token inputs have shape `[B,T]`; hidden states `[B,T,d]`; next-token logits
`[B,T,V]`. Token IDs, padding policy, position indices, and tokenizer identity
must agree with the model configuration before weight shapes can mean anything.
An architecture owns these computations and compatible weights; it does not own
an optimizer, data iterator, or serving endpoint.

## One attention head

For a single sequence, projection matrices form `Q`, `K`, and `V_values` from
hidden states. With key/query width `d_k`, scaled dot-product attention is:

```text
scores  = Q K^T / sqrt(d_k) + causal_mask
weights = softmax(scores, over key positions)
output  = weights V_values
```

The mask excludes key positions later than the query position, conceptually by
adding negative infinity before softmax. This is the scaled-attention and decoder
masking construction described in
[Attention Is All You Need, section 3.2](https://arxiv.org/html/1706.03762v7).
Multiple heads and output projection combine such value mixtures; they do not
relax causal access to future tokens.

## Keep finite scaled attention scores

A score is `sum(q[i] * k[i]) / sqrt(d_k)`. Finite coordinates can yield
products outside the binary64 range, and finite products can have an
out-of-range sum. Subtracting the maximum before softmax keeps exponentials
bounded once scores exist. It happens after these earlier operations.

Take a width-three query `(M, M, 1)` with `M = 2^520` and two keys
`(M, -M, 1)` and `(M, -M, 0)`. Both dot products contain `2^1040`
and `-2^1040`. Each term exceeds the binary64 range. They cancel exactly,
leaving scaled scores `1/sqrt(3)` and `0`. The first key receives
`1 / (1 + exp(-1/sqrt(3)))` of the attention weight, about 0.6405.
Replacing both scores with zero would give each key half the weight.

Scaling can also bring the sum into range. At width two, two products of
approximately `1e308` add to about `2e308`. Multiplying by
`1/sqrt(2)` gives about `1.414e308`, which rounds to a finite float.

The normal path uses floating-point products and `math.fsum`. If that score
overflows, the shared attention kernel recomputes the products, sum and scale
from the exact fractions represented by the input floats, then rounds the
final score once. If that result rounds out of range, the kernel raises
`ValueError`. The same calculation applies to dense and cached decoding.
[Python rational arithmetic](https://docs.python.org/3.11/library/fractions.html) · [Executable examples](../../tests/unit/test_incremental.py)

## Keep finite matrix entries after cancellation

Each entry in a matrix product is a dot product between one row and one
column. The entry can be representable even when the individual products
overflow. For example, let `M = 2^520`. The row `(M, M, 1)` projected onto
the column `(M, -M, 1)` gives `2^1040 - 2^1040 + 1 = 1`.
Binary64 multiplication rounds the first two terms to positive and
negative infinity, so a floating-point sum has lost the cancellation.

The reduction itself can also overflow. Four products of magnitude
`2^1023` fit individually. In the order `+a, +a, -a, -a, +1`, the first
two terms reach `2^1024`, while the final entry is again 1. In either
case the shared matrix multiplication retries the dot product with the
exact fractions represented by the inputs and rounds the entry once.
The ordinary path still sums rounded products with `math.fsum`.

In the executable example, three tokens project to the values `0, 1, 0`.
Their queries and keys are zero, so the last token puts one third of its
attention on each position. The output projection routes the surviving
`1/3` to the final hidden coordinate, which passes through two `tanh`
layers before the head reads it. Full and cached decoding both match
`tanh(tanh(1/3))`. A projection whose final entry is too large still
raises a model error.
[Projection and cache tests](../../tests/unit/test_incremental.py)

## Two-token analytical example

Take one-dimensional values `[2,6]` and queries/keys whose dot products are zero.
At position 1, the mask leaves only value 2, so its weight is 1 and output is 2.
At position 2, both allowed scores are equal, so weights are `[1/2,1/2]` and
output is 4. Replacing the future value 6 with 1000 must leave position 1 at 2.
This gives an independent test oracle rather than comparing two copies of the
same attention code.

The blueprint additionally names RMSNorm, RoPE, and SwiGLU. Their exact formulas,
epsilon, position conventions, parameter shapes, and precision behavior need
their own documentation when implemented. Merely naming these components does
not prove that a model uses them correctly.

## Preserve small losses for confident predictions

Let `m` be the largest logit, `j` the index of one such logit, and `t` the
target. With `r = sum(exp(z[i] - m), i ≠ j)`, the negative log probability
of the target is `log1p(r) + (m - z[t])`. The shifted exponential at `j`
is exactly one, so `r` describes all the other classes' mass relative to
`j`. If the maximum is tied, the other maximal logits contribute one each.

For logits `[0, −40]` and target `0`, the loss is approximately
`4.24835 × 10⁻¹⁸` nats. Adding that mass to one first rounds to `1.0` in
binary64. `log1p(r)` keeps the small result. The derivative for the winning
logit is `−r / (1 + r)` and the competing logit's derivative is
`r / (1 + r)`. Computing the winning derivative directly keeps the same
mass in both gradients. Their equal and opposite signs also follow from
the fact that adding a common constant to both logits leaves the loss
unchanged. With the second logit as target, the loss is about `40` nats.

The architecture returns the loss and gradient summed over supervised
tokens. The trainer uses the target count to average these sums. In a
packed example with one supervised token, the positive loss and negative
winning gradient reach the first AdamW update directly.
[Owner tests](../../tests/unit/test_attention.py) · Packed training check (local Lab record `docs/results/2026/11-20/confident-token-loss.md`)

## Keep the gradient of a dominant attention score

An attention context is a weighted sum of value vectors. For scores `s`,
weights `p = softmax(s)`, and sensitivities `a[i] = dLoss/dp[i]`, the score
derivative is `g[i] = p[i] × (a[i] − sum(p[j] × a[j]))`. Adding the same
constant to every visible score leaves `p` unchanged, so the derivatives
over those scores sum to zero.

For scores `[0, 40]`, scalar values `[0, 1]`, and unit upstream sensitivity,
the lower weight is about `4.24835 × 10⁻¹⁸`. The higher weight and the
weighted value both round to `1.0` in binary64. Computing the higher
derivative with `1.0 − 1.0` loses the positive part of the gradient. The
lower derivative remains approximately `−4.24835 × 10⁻¹⁸`. When a weight
rounds to `1.0`, both attention implementations recover its score derivative
as the negative sum of all the others. This gives the higher score the
matching positive derivative and preserves sensitivity to changes in the
score gap, even when the forward value rounds to one.

Token masks exclude invisible keys, which have zero weight and zero score
gradient. The scalar regressor uses this calculation for softmax attention.
The linear attention gradient uses its existing direct derivative. The
token decoder tests the query and key gradients at gaps of 40 and 700. A
separate packed-training check measures the first Adam moment from an actual
tokenizer, packed mask and architecture gradient.
[Regression attention](regression-attention.md) · Packed attention verification (local Lab record `docs/results/2026/11-20/saturated-attention-gradient.md`)

## Why cache equivalence matters

A generation cache reuses keys and values for the prior prefix. Under the same
weights, token prefix, positions, masks, and deterministic evaluation settings,
the next-token logits from cached incremental execution should agree with a full
prefix forward pass within a declared numerical tolerance. Comparing generated
text alone can hide logit errors when greedy choices happen to stay unchanged.

Cache agreement must cover multiple prefix lengths, batch/padding conventions,
reset between requests, and position changes. Dropout or stochastic sampling
needs controlled state before a deterministic comparison is meaningful. Precision
and backend differences can require tolerance rather than bit equality.

The [incremental CPU derivation and worked example](kv-decoding.md) give the
equations, tested equivalence and scope of the local implementation.

## Acceptance for the first implemented family

- Check declared input/logit shapes and reject invalid token, position, context,
  and weight/config compatibility instead of silently changing the model.
- Pin the two-token result above; perturb future inputs and verify earlier
  logits remain unchanged under the causal contract.
- Check small gradients against independent finite differences on a bounded
  smooth example, with tolerances and the chosen numeric precision recorded.
- Check cache/full-prefix logit agreement and independent cache/reset behavior.
- Exercise finite softmax behavior on large logits and the declared treatment of
  fully masked rows; undefined inputs must not quietly produce accepted NaNs.
- Round-trip permitted weights/configuration and load them through an independent
  installed consumer with matching tokenizer and architecture identities.

A deterministic local forward pass does not prove training convergence, general
reasoning, backend-wide portability, real serving performance, or safety. A
weight export also does not contain optimizer/data/RNG resume state unless a
trainer explicitly supplies it through its separate checkpoint contract.
