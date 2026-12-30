# Incremental KV decoding

The two-layer CPU reference uses causal attention. At layer `l`, the current
hidden state `x_t` at zero-based position `t` provides a query `q_t`, a key
`k_t` and a value `v_t`. The query compares with keys at positions
`0..t` using dot products scaled by `1/sqrt(d)`. Softmax over those scores
weights the values at the same positions. The layer applies its output
projection, adds the residual, then takes `tanh`.

At position `i`, the first layer saw only positions `0..i`. The second
layer's inputs at those positions are already fixed. Induction over layers
and positions gives the same key and value at `i` during every later
forward pass. The decoder can cache those two vectors per layer and compute
only the new row. It must still read every visible key and value to process a
new position. [Scaled causal attention](https://arxiv.org/html/1706.03762v7) ·
[Transformers cache explanation](https://huggingface.co/docs/transformers/en/cache_explanation)

## Worked example

Use width one, zero queries and keys, and identity value and output projections.
Suppose the token plus position embeddings at the first two positions are
`0.2` and `0.9`. The first layer produces the following states.

```text
y_0 = tanh(0.2 + 0.2)
y_1 = tanh(0.9 + (0.2 + 0.9)/2)
```

The first layer caches the values `0.2` and `0.9`. The second layer
caches `y_0` and `y_1`, giving output `tanh(y_1 + (y_0 + y_1)/2)` at
position 1. Using the first layer's cached values in the second layer changes
the answer. Resetting the position counter changes the lookup for the second
token. The unit test constructs actual weights for this example.

## Use and verify

```python
from model_architectures import KVDecoder, forward, iter_generate, make_parameters

p = make_parameters(9, 16, dimension=3, seed=5)
tokens = [1, 2, 5]
decoder = KVDecoder(p)
assert tuple(decoder.append(token) for token in tokens) == forward(tokens, p).logits
print(tuple(iter_generate(tokens, p, max_new_tokens=3, eos_id=0)))
```

`append` accepts one vocabulary ID and advances only when the complete row
is finite. Each instance snapshots its parameter arrays once. Start one
instance per independent, contiguous, unpadded prompt. The iterator yields one
greedy token before computing the next row and includes an emitted EOS. A
request must fit the context limit, even if EOS could stop generation earlier.
The portable weight format retains its historical `cache` configuration value.

Full and cached decoding share the same scaled-score and matrix calculations.
An out-of-range score or projection leaves the decoder at its previous position.
[Worked score calculation](theory.md#keep-finite-scaled-attention-scores) · [Worked projection](theory.md#keep-finite-matrix-entries-after-cancellation)

For a length-five prompt and three outputs, full recomputation evaluates prefix
lengths 5, 6 and 7. Each length `n` has `n(n+1)/2` visible pairs per layer,
so the two layers evaluate `30 + 42 + 56 = 128` attention scores. The KV path
evaluates each row once and uses 56 scores through position 6. After `n`
tokens, two layers hold `4nd` scalar key/value elements. At width one and
seven positions that is 28 scalars, or 224 bytes of float64 values before
Python object and container overhead.

The tests compare full logit rows bit-for-bit on the tested Python runtimes,
including context and vocabulary limits, and test isolation, overflow, ties
and lazy EOS handling. The score count is algorithmic work. Latency and actual
memory require separate measurements.

## Share an exact prefix within one batch

Two causal sequences with identical token IDs at the same prefix positions
have identical hidden states, keys and values on that prefix under the same
weights. Each suffix then attends to that prefix and its own earlier rows.
`generate_batch` validates each input, computes the longest common prefix
once, and gives each sequence its own append lists with shared immutable
prefix vectors. If the first IDs differ, each lane starts at position zero.
If a prompt is the whole common prefix, that lane can start decoding from
the prefix's last logits. PagedAttention uses related prefix sharing in
a paged GPU runtime. [Kwon et al., §4.3](https://arxiv.org/abs/2309.06180)

```python
from model_architectures import generate, generate_batch, make_parameters

params = make_parameters(9, 16, dimension=3, seed=5)
prompts = [[1, 2, 3], [1, 2], [1, 2, 8, 4]]
budgets = [3, 0, 4]
assert generate_batch(prompts, params, max_new_tokens=budgets, eos_id=0) == tuple(
    generate(prompt, params, max_new_tokens=budget, eos_id=0)
    for prompt, budget in zip(prompts, budgets, strict=True)
)
```

Use one to eight nonempty unpadded prompts, one nonnegative budget per
prompt, and an optional shared EOS vocabulary ID. Each lane's prompt plus
budget must fit the model context. Results are returned in input order.
Each lane applies its own stopping decision and includes its emitted EOS.
The decoder processes suffixes sequentially and discards its caches after
the call.

For `B` lanes sharing `P` prefix positions, independent KV decoding repeats
the prefix `B` times. The two layers each evaluate `1+2+…+P` scores there.
Batch sharing therefore saves `(B−1) × P × (P+1)` scores. With three requests
and a common two-token prefix the saving is `2 × 2 × 3 = 12`. Lab measured
154 scores independently and 142 with sharing on the same authored prompts.
This measures work in the attention calculation. Hardware throughput, memory
footprint and tail latency need their own experiments.
Lab's batch study (local Lab record `docs/results/2026/11-19/kv-prefix-batch.md`)
