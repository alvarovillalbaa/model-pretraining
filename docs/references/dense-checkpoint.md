# Local FP32 checkpoint storage

The [optional storage adapter](../../src/model_pretraining/dense_checkpoint.py)
connects [DenseSteps](dense-step.md) and [DenseSampler](dense-sampler.md).
The caller supplies a compatible PyTorch runtime, a trusted existing private
directory, an unused file name and a positive integer byte limit. Use a
little-endian system with POSIX hard links and directory synchronization.

## Write and select a boundary

After committing the matching sampler receipt at a scheduled checkpoint,
keep the live model, optimizer and sampler unchanged until the callback
returns. Keep the returned file digest in a separately trusted run record.

```python
from model_pretraining.dense_checkpoint import checkpoint_writer, read_checkpoint
from model_pretraining.dense_sampler import DenseSampler

pin = steps.checkpoint(
    next_batch_sha256=sampler.next_batch_sha256,
    sampler_sha256=sampler.sampler_sha256,
    write=checkpoint_writer(torch, path, sampler_state=sampler.checkpoint(),
                            max_bytes=limit),
)
```

The writer checks sizes before creating a temporary file in that directory.
It copies contiguous FP32 tensor values in tiles of up to 1 MiB, checks
finiteness, second moments and step counts, synchronizes the file, publishes
it by exclusive hard link, then synchronizes the directory. Existing files
are never replaced. Reconcile interrupted writes manually. An interruption
may leave a temporary file or a complete destination without a recorded pin.

## Restore from a trusted selection

Use the independent digest, original ordered training release, sampler
options and a fresh compatible update adapter.

```python
loaded = read_checkpoint(torch, path, expected_sha256=pin, max_bytes=limit)
restored = DenseSampler.restore(
    original_documents,
    checkpoint=loaded.sampler_state,
    expected_sha256=loaded.record["sampler_sha256"],
    **options,
)
fresh_steps.restore(
    loaded.record, loaded.weights, loaded.moments,
    sampler_sha256=restored.sampler_sha256,
    next_batch_sha256=restored.next_batch_sha256,
)
```

The reader verifies the whole regular file before allocating tensors, checks
the exact size from the inventory, and recomputes the digest as it decodes
CPU tensors. The sampler reconstructs the document order. The update adapter
checks the graph, runtime, configuration and saved learning rate. Discard a
failed restore. A digest only identifies bytes. A trusted origin, permission
to use the data and the intended checkpoint selection remain caller duties.

## Format and budgets

Version 1 starts with the ASCII bytes `DENSEF32`, version byte 1, and a
little-endian uint32 header length. The canonical UTF-8 JSON header, at
most 256 KiB, contains the boundary record, sampler state, one PyTorch 2.4
AdamW parameter group and ordered weight names and dimensions. Each parameter
contributes its weight, first moment, second moment and scalar step in that
order as contiguous little-endian FP32. The format has no pickle data,
executable objects, training rows or built-in trust store.

Budget 12 bytes per coordinate and 4 bytes per parameter tensor, plus the
header and 13-byte prefix. The 300,459,008-coordinate reference needs
3,605,508,096 bytes before scalar steps and metadata. The file cap is
independent of memory admission. Restore needs CPU space for the full
payload alongside the fresh adapter, sampler, temporary buffers and runtime
overhead. Check local storage and memory before any physical use.

## Software checks

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests/optional -p test_dense_checkpoint.py -v
```

The [tests](../../tests/optional/test_dense_checkpoint.py) use six authored
weight coordinates, synthetic AdamW values and temporary files capped at
4 KiB. They check exact tensor bytes, both schedule boundaries, stale pins,
corrupt state, size limits, exclusive writes and cleanup. Full-size storage,
physical model restore, optimizer updates, restart equivalence and crash
recovery under power loss remain unverified.
