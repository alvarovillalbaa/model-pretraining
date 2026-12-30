# 300M reference checks

The [from-scratch specification](https://github.com/alvarovillalbaa/model-pretraining/blob/2afd7c48dc02f3e4fbe4d3244f5f9dfc8ffbdeac/docs/specs/from-scratch.md)
sets the engineering schedule. Use `model_pretraining.reference.validate_recipe(recipe, manifest)`
with a parsed Lab experiment and the independently supplied
`model_architectures.family.manifest("lab-300m")` record. The SHA-256 pin binds
every tensor's dimensions, random initialization and the readout alias.
The function validates model and schedule only. It grants no data, hardware
or spending permission.

| Recipe | Non-padding tokens/update | Length | Updates | Checkpoints | Evaluation |
|---|---:|---:|---:|---|---|
| Smoke | 8,192 | 512 | 128 | 64 and 128 | Unspecified |
| Pilot | 65,536 | 2,048 | 2,048 | Every 256 | Every 128 |

Both recipes were read from AI Lab at `e89b7a1`. Their totals were
1,048,576 and 134,217,728 tokens. The offline checks rejected a changed
exposure, interval and width on both. Synthetic checkpoint observations
matched exactly and detected a changed optimizer digest. The tested schedule
is a projection. The approved CPU `Trainer` remains bounded at 65,536
parameters. No scaled optimizer, restart experiment or training job ran.

## Loss and attention example

```python
from model_pretraining.reference import packed_loss, packed_targets

tokens = [6, 65, 3, 6, 66, 3, 4]
layout = packed_targets(tokens, eos_id=3, pad_id=4)
assert layout["labels"] == [65, 3, None, 66, 3, None, None]
assert layout["attention_starts"] == [0, 0, 0, 3, 3, 3, None]
result = packed_loss(tokens, ((0.0,) * 65536 for _ in tokens), eos_id=3, pad_id=4)
assert result["count"] == 4 and result["non_padding_tokens"] == 6
```

Predict each next ID inside its document. Two BOS positions and two
character positions contribute loss. The two EOS labels are counted once
each. No edge predicts the next document's BOS or a pad token. The uniform
reference has mean loss `log(65536)`. A masked logit row can be `None`.
The optional gradient callback receives the scored position and
`softmax(logits) − one_hot(target)` for the loss sum. Divide by the total
scored count across the accumulated batch for the mean gradient.

For model logits pass `decoder_factory=model.decoder` to `evaluate_packed`
with the same tokens, EOS and PAD. Each new document receives a fresh
decoder, so its prefix and rotary positions are independent. This path
streams one vocabulary row at a time. A full reference forward is slow.

## Resource and restart boundaries

`training_memory` counts FP32 weights, gradients and two AdamW moments.
Those vectors alone require 4,807,344,128 bytes. Add explicit activation,
temporary and checkpoint bounds before comparing to available device bytes.
Real allocator headroom and mixed precision need separate measurement.

`compare_restart` checks two boundary observations with the recipe digest,
checkpoint update, non-padding cursor, zero pending accumulation position,
finite loss and SHA-256 identities for the model, tokenizer, data, RNG,
optimizer, scheduler, gradient scaler, pending gradients, next batch and fixed
prompt logits. Use a digest of a canonical explicit absence when a component
such as the scaler is disabled. Compare independently captured records.
Matching digests alone cannot establish that the underlying experiment ran.

Run `PYTHONPATH=src python3.12 -B -m unittest discover -s tests/unit -p 'test_reference.py'`.
The source checks require no installs, output files or provider access.

## Evaluation in vocabulary tiles

The [tiled reducer](../../src/model_pretraining/tiled_loss.py) accepts
CPU logits from a caller-selected model. Use the same next-token labels
as in the example above. Each tile covers every position and a contiguous
interval of the vocabulary. A missing, repeated or overlapping interval
invalidates the result.

```python
from model_pretraining.tiled_loss import tiled_loss

tiles = model.logit_tiles(tokens, eos_id=3, pad_id=4)
result = tiled_loss(torch, tiles, layout["labels"])
```

Keep the running maximum, scaled sum of exponentials and selected logit
for every scored query. When the maximum increases from m to M, multiply
the previous sum by exp(m − M) before adding the new tile's contributions.
For 13 equal logits this gives log(13) even at a very large common offset.
Only CPU floating-point tensors are accepted. This operation detaches
logits and supplies no gradients. Across blocks, divide total summed nats
by the total number of targets. The optional tests require an existing
PyTorch runtime.
