# Export and verify the lab-300m weights

The [dense graph](december-family.md#differentiable-graph) has 182 state
entries. Its single embedding also serves as the readout. A complete FP32
payload takes 1,201,836,032 bytes in 1,057 tiles. The largest tile is
3,014,656 bytes. Budget separately for the source state, temporary copies,
descriptor and destination.

Use an existing PyTorch runtime. The caller supplies the model state at a
stable checkpoint, a new staging sink and independently verified tokenizer
and checkpoint SHA-256 digests. Pause mutations until export finishes.

```python
from hashlib import sha256
from model_architectures.weight_tiles import export_weights, WeightTiles

pins = dict(tokenizer_sha256=tokenizer_pin, checkpoint_sha256=checkpoint_pin)
raw = export_weights(torch, model.state_dict(), sink, max_bytes=1_201_836_032, **pins)
descriptor_pin = sha256(raw).hexdigest()
```

The byte cap applies to the binary payload. Each `sink.write(bytes)` must
return the exact byte count. A failed operation may leave a partial staging
object. Publish only after successful export, durable storage and readback
verification. Keep the descriptor digest in a separately trusted record.

For readback, `read_at(offset, size)` must return precisely that range as
`bytes` from the start of the payload. Supply the trusted descriptor digest
and both provenance pins.

```python
reader = WeightTiles(torch, raw, read_at, expected_sha256=descriptor_pin, **pins)
reader.verify()
norm = reader.tile("final_norm", 0)
tail = reader.tile("layer.1.up", 2816)
assert tuple(tail.shape) == (128, 1024)
```

Matrices use consecutive blocks of 256 complete rows and a final remainder.
A norm vector occupies one tile at zero. Names sort lexicographically.
Each tile is contiguous row-major little-endian FP32. The descriptor uses
compact, key-sorted UTF-8 JSON with no trailing newline. It binds the family
manifest hash, provenance, tensor names, offsets, dimensions, sizes and tile
digests. The reader recomputes the allowed layout locally. Every access
checks the exact bytes and finiteness, then returns an independent CPU
tensor. A full pass checks all declared ranges. Storage length outside the
declared payload and correctness of the supplied provenance remain the
caller's responsibility.

## Run the exported model

The [tiled CPU decoder](../../src/model_architectures/tiled.py) uses the
same range contract, tied readout and [generation policies](december-generation.md).
The exported scales are required for every RMS normalization layer.
The reader has no random fallback.

```python
from model_architectures.tiled import TiledWeights
from model_architectures.generation import generate

model = TiledWeights(torch, raw, read_at, expected_sha256=descriptor_pin, **pins)
model.verify()
logits = model.forward([66, 50000, 39123])
response = generate(model, [66, 50000, 39123], max_new_tokens=1)
```

FP32 matches the export dtype. Pass `dtype=torch.float64` only for a
separate numerical comparison. A matrix-vector reduction can round
differently from a matrix product. For an isolated FP32 token the decoder
projects two copies of the row and uses only the first result. This keeps
the matrix reduction used by prefill without advancing positions, caching
an extra token or changing the attention window. Other kernels and
machines can still differ. Verify tolerances on the selected runtime.

## Local checks

Run `PYTHONPATH=src python3.11 -B -m unittest discover -s tests/optional -p 'test_weight_tiles.py'`
in an environment with PyTorch. The isolated checks exercise a small binary
fixture and the full shape inventory. They allocate no full model, train no
weights and establish no checkpoint release.
