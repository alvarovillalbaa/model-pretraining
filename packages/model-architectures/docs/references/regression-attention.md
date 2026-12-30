# Continuous regression with residual attention

Last updated: 2026-11-19

The `model_architectures.regression_attention` module accepts a set of
labeled demonstrations and one unlabeled numeric query. Each block
uses one attention head and updates one scalar channel per row. Fixed
feature coordinates stay available at every depth. All attention keys
and values come from the support set. Query labels enter the loss after
the forward pass.

## Architecture and equations

Append a 1 to each feature vector `x` to permit affine effects. Start the
scalar state with the observed support labels and a zero for the query.
One block has a learned matrix `W`, vector `u`, and scalar `a`. Rows
`i` receive updates from support rows `j` according to these equations.

```text
score[i,j] = x[i]ᵀ W x[j]
value[j] = uᵀ x[j] + a * state[j]
update[i] = sum_j attention[i,j] * value[j]
next_state[i] = state[i] + update[i]
```

Linear attention uses `attention[i,j] = score[i,j] / support_size`.
Softmax attention normalizes each row by exponentiating the scores
after subtracting their maximum. Linear weights can be signed.
Softmax weights sum to one, so each layer's query update lies between
the smallest and largest projected support values at that layer.
The final query state is the prediction.

Jointly permuting demonstration features and labels preserves the same
support set. Every query is evaluated separately. For the linear mode
and a fixed support set, `x_query` enters only through bilinear scores
against fixed support keys. The prediction is affine in the query at any
depth. Softmax can vary nonlinearly with the query. These are
architectural properties that constrain the functions a fit can learn.

## Relation to a regression update

For half mean squared error, the parameter gradient at zero is
`−Xᵀy/n`. Gradient descent at rate `η` therefore predicts
`η x_queryᵀXᵀy/n` after the first step. One linear-attention block
recovers that query formula when `W = η I`, `u = 0`, and `a = 1`.
The module learns unconstrained values for these parameters and tests
predictions empirically. The construction is related to the linear-attention
and gradient-descent equivalence studied by von Oswald et al.
[ICML paper](https://proceedings.mlr.press/v202/von-oswald23a.html)

For features −1 and 1 with labels −2 and 2, take `W` with only the
feature–feature entry set to 1 and put `u=0`, `a=1`. A query at 2
has scores −2 and 2. Linear attention predicts
`((-2)*(-2) + 2*2) / 2 = 4`. Softmax attention with those same scores
predicts `2 tanh(2)`, approximately 1.928.

## Gradients and weights

The loss for one labeled query is `(prediction - target)² / 2`.
With output `update[i]`, the score derivative of that update is
`value[j]/n` for linear attention. For softmax it is
`attention[i,j] * (value[j] - update[i])`. The backward pass propagates
the query's scalar loss through all layer residuals and support-state
updates. Unit tests compare every parameter derivative with independent
central differences in both attention modes.

For a softmax row whose largest weight rounds to `1.0`, the backward pass
recovers the dominant score derivative from the remaining scores. The
one-layer tests compare score gaps of 40 and 700 with a decimal calculation.
[Derivation and worked example](theory.md#keep-the-gradient-of-a-dominant-attention-score)

Each block stores the `(d+1) × (d+1)` matrix in row-major order,
then the `d+1` projection values, then the scalar gain. Two layers
with two original features have 26 trainable parameters. Supported
configurations have 1–4 input features, 1–4 layers, and at most 32
support examples. Weight serialization uses the distinct canonical
`regression-attention/v1` JSON schema. The caller supplies the expected
SHA-256 to load. The artifact carries architecture and weights.

### Python entry point

```python
from model_architectures.regression_attention import RegressionConfig, evaluate

config = RegressionConfig(features=1, depth=1, max_context=2)
weights = (1, 0, 0, 0, 0, 0, 1)
result = evaluate(config, weights, [[-1], [1]], [-2, 2], [2])
assert result.prediction == 4
```

`make_weights(config, seed)` returns a repeatable initialization.
`evaluate(..., target=value, gradient=True)` additionally returns
one scalar loss and a gradient in the same parameter order.
`dump_weights(config, weights)` and
`load_weights(raw, expected_sha256=...)` transfer the fixed model
to an independent inference consumer.
