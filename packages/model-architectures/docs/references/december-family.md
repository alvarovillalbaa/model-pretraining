# December family and dense CPU reference

The [December design](https://github.com/alvarovillalbaa/model-architectures/blob/cf29391619576e67ba612c64bc9c93d54021fa1a/docs/specs/family.md)
defines five configurations. From this source tree use Python 3.11+ with
`PYTHONPATH=src`. The shape path has no tensor allocation.

```python
from model_architectures.family import FAMILY, manifest, validate_model

for name in FAMILY:
    record = manifest(name)
    assert validate_model(record["model"]) == record
    print(name, record["parameters"], record["active_proxy"])
```

| Model | Unique coordinates | Active proxy per token |
|---|---:|---:|
| lab-300m | 300,459,008 | 300,459,008 |
| lab-1b | 1,004,619,776 | 1,004,619,776 |
| lab-3b | 2,976,107,520 | 1,786,948,608 |
| lab-7b | 6,989,189,120 | 2,431,029,248 |
| lab-32b | 32,002,418,688 | 6,402,766,848 |

The readout aliases the embedding. For 300M, the shared terms contribute
`(65536 + 1) × 1024`. Each of twenty layers contributes two norm vectors,
two square projections, two 256-row projections and three FFN projections
with intermediate width 2,944. The sparse proxy counts gate work, top-1
experts and half participation in the selected depth layers. It excludes
context cost, transfer and dispatch. The isolated `depth_route` threshold
operates on caller-supplied causal scores only. Sparse execution remains open.

## Reproduce the complete graph check

The CPU path uses no external array package. Set the tokenizer digest to the
one independently verified by the consumer. This example uses the fixed
UTF-16 artifact tested in the [local receipt](../results/2026/12-26/reference.md).

```python
from hashlib import sha256
from model_architectures.dense import DenseReference

pin = "dc9fbd3ab49ca83dd28d3d1ae1adf57239c58c61d840e64a77e4f989c3338bb6"
model = DenseReference(seed=23, tokenizer_sha256=pin)
decoder = model.decoder()
first = decoder.extend([6])
second = decoder.extend([65])
raw = model.initialization()
fresh = DenseReference.restore(raw, expected_sha256=sha256(raw).hexdigest(),
                               tokenizer_sha256=pin)
assert second == fresh.forward([6, 65])
```

Every bias-free matrix row has a stable address formed from the initialization
digest, tensor name and four-byte little-endian row number. SHAKE128 supplies
signed little-endian 16-bit integers scaled by 2⁻²⁰, or 2⁻²³ for residual
outputs. This is a discrete uniform initialization. Coordinates have
independent addresses even when values coincide. `parameter_row` exposes
these initial values and the separate unit RMSNorm vectors to external
consumers. The serialized recipe reconstructs initialization only. A trained
weight export must store all updated coordinates separately.

Inference uses Python float64 reductions, RMSNorm epsilon 1e-5, adjacent
pair RoPE with base 10,000, eight 128-wide queries grouped in fours over two
KV heads and SwiGLU. Each token attends only to accumulated keys including
itself. A fresh decoder starts at position zero. A failed extension rolls
back its private cache. Inputs are unpadded IDs, with a 2,048-token context.
`forward` and `extend` return last-position logits. `generate` selects
the smallest maximal ID, stopping on EOS or the supplied output limit.
Recomputing rows saves resident memory and makes this a slow numerical
reference. This streaming path has no gradient or optimizer.

## Differentiable graph

The separate `torch_dense` adapter takes a PyTorch module explicitly. Neither
the package nor the adapter imports PyTorch. The caller selects the device.
Use `meta` to validate all tensor shapes and gradient paths without allocating
the full weight arrays. This example assumes PyTorch is already available.

```python
import torch
from model_architectures.torch_dense import build_dense

model = build_dense(torch, seed=23, tokenizer_sha256=pin, device="meta")
assert model.embedding is model.readout
assert sum(p.numel() for p in model.parameters()) == 300459008
ids = torch.empty(2, 512, device="meta", dtype=torch.long)
logits = model(ids, eos_id=3, pad_id=4)
assert logits.shape == (2, 512, 65536)
```

For real storage the factory copies 32 rows at a time from the streaming
reference. Build directly on the selected device after checking resource
limits. An empty tensor allocation from a meta model would leave the
parameters uninitialized. FP32 weights alone occupy 1,201,836,032 bytes.
FP64 and BF16 can also be requested. BF16 rounds initial coordinates
and promotes normalization and attention reductions to FP32. The explicit
attention matrices grow quadratically with sequence length. Include them,
the vocabulary logits, backward intermediates and optimizer in device planning.

Supply a batch of int64 token IDs, each row containing one or more
documents separated by EOS, followed by optional suffix padding. The first
post-EOS token restarts position zero. Every query may see only keys in its
own document up to and including itself. Padded queries contribute zero
attention and return zero logits. Mask their targets and all outgoing EOS
edges in the objective. Meta tensors carry no values, so value-level input
checks run only on real tensors.

The returned module exposes one state entry per manifest tensor. Store the
state dictionary separately from `initialization()`, which always describes
the original random base. The trainer owns optimizer state, checkpoints and
training receipts. See the [source checks](../results/2026/12-26/reference.md#differentiable-graph-checks)
for the scope of validation.

## Tiled CPU inference

The [float64 CPU implementation](../../src/model_architectures/tiled.py)
reconstructs the initial weights in tiles of up to 256 rows. It requires a
caller-supplied PyTorch module and uses the same tied, discrete weights and
unit norm scales as the scalar reference.

```python
import torch
from model_architectures.tiled import TiledReference
from model_architectures.generation import generate

model = TiledReference(torch, seed=23, tokenizer_sha256=pin)
sample = generate(model, [6], max_new_tokens=2, seed=23, stop_ids=(3,))
```

`decoder().extend` and `forward` accept one unpadded prefix. Reuse an
incremental decoder only within the same request. The decoder prepares
new keys and values separately and commits them after a finite result.
Up to 2,048 positions fit the graph. The float64 KV tensors alone occupy
160 MiB at that length. During an extension both old and new copies can be
live. The transient activation and attention buffers are additional.

`logit_tiles(tokens, eos_id=3, pad_id=4)` returns pairs of vocabulary offset
and CPU tensor shaped `[positions, tile_width]`. Consume each tile as it
arrives. For pretraining, EOS starts a new position sequence on the next
token. For packed conversations, set `chat_bos_id=6` here or on the
differentiable graph. Only BOS resets the conversation. The answer can
then attend to the user preceding the message end. Pass an audited chat
layout because the graph checks boundaries and leaves role grammar to
the formatter. The CPU path handles random initialization only.
