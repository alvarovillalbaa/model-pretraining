# Bounded generation for the 300M reference

The [December CPU model](december-family.md) exposes a request-local decoder.
The `model_architectures.generation.generate` function uses that decoder directly.
It accepts a nonempty, unpadded sequence of vocabulary IDs. Explicitly supply
control-token policy for the selected tokenizer. The example uses the fixed
UTF-16 artifact from the [initialization check](../results/2026/12-26/reference.md).

```python
from model_architectures.dense import DenseReference
from model_architectures.generation import generate

pin = "dc9fbd3ab49ca83dd28d3d1ae1adf57239c58c61d840e64a77e4f989c3338bb6"
model = DenseReference(seed=23, tokenizer_sha256=pin)
result = generate(model, [6], max_new_tokens=2, cache_tokens=3,
                  stop_ids=(3,), blocked_ids=(0, 1, 2, 4, 5, 6),
                  temperature=0, seed=23)
print(result["token_ids"], result["finish_reason"])
```

The model starts from random initialization. Each step computes the full
reference forward with streaming matrix rows. This can take tens of seconds
per token. Output IDs may form incomplete Unicode sequences. An application
that needs valid text must apply its tokenizer's incremental constraints
and check the final sequence before decoding.

## Accounting and controls

- The prompt plus the entire requested output must fit `cache_tokens`, at
  most 2,048. A call allocates one fresh decoder. After the prompt, each step
  appends only the preceding sampled token. The result reports the last
  computed cache length as `prompt_tokens + generated_tokens − 1`. The last
  generated token requires no further forward pass. No request shares a cache.
- Static `allowed_ids` defaults to the full vocabulary. The function removes
  `blocked_ids` and intersects the result with any `token_policy(prefix)`
  output. The callback receives the prompt and all generated IDs as an
  immutable tuple and returns a list, tuple, range or set of valid IDs.
  An empty intersection fails before the next model call.
- At temperature zero, the smallest ID among the highest allowed logits wins.
  With a positive temperature, rank by logit then ID, keep up to `top_k`
  entries when supplied and apply temperature-scaled softmax. Keep the
  shortest leading prefix reaching `top_p` probability, default 1, and
  sample proportionally within it. A private RNG uses `seed` in
  `[0, 2**63)`. Reproduction requires the same model, runtime, prefix,
  sampler settings and deterministic callbacks.
- Stop checks include the triggering token. A `stop_ids` match comes first,
  then a suffix in `stop_sequences`, then an optional `stop_policy(output)`
  boolean. Sequences and the stop callback see generated tokens only. The
  corresponding finish reasons are `stop_id`, `stop_sequence` and
  `stop_policy`. Otherwise the result ends at `length`.

For example, after filtering, three candidate masses 4, 2 and 1 retain only
the first at `top_p=0.55` and the first two at `top_p=0.8`. At zero
temperature both settings select the first ID. Preserve the caller's policy
and tokenizer revision with any saved output. The result omits the prompt
and does not serialize executable callbacks.

Run the scripted selection and cache checks from the owner repository.

```sh
PYTHONPATH=src python3.12 -B -m unittest discover -s tests/unit -p 'test_generation.py'
```

These checks use supplied logits and a recording decoder. They establish
policy arithmetic and cache protocol behavior. The full model's language
quality, training and serving throughput are separate measurements.
