# Explicit FP32 updates for the December reference

Last updated: 2026-12-26

[Schedule and labels](december-reference.md) · [Update adapter](../../src/model_pretraining/dense_step.py)

The caller provides a PyTorch-compatible runtime, a full trainable model,
an authorized ordered token batch and storage. The package imports no tensor
runtime by default. Local interface checks used an existing PyTorch 2.4.0
runtime. This adapter does no sampling, downloading, checkpoint discovery
or provider submission.

## Inspect without allocating weights

Use the caller's `model_architectures.family.manifest("lab-300m")` as
`inventory`. For the graph returned by `build_dense(torch, seed=23,
tokenizer_sha256=pin, device="meta")`, call
`validate_graph(torch, model, inventory, seed=23, tokenizer_sha256=pin)`.
The expected result is 300,459,008 trainable coordinates with exactly one
embedding parameter. A meta graph cannot execute an optimizer step.

## Supply one authorized batch

Before building a physical model, use `training_memory` to check the available
bytes against FP32 parameter, gradient, AdamW, activation, temporary and
checkpoint storage. Include the logits and full attention matrices for the
chosen microbatch. The constructor checks caller estimates again. There is
no automatic hardware allocation or admission based on free disk space.

`DenseSteps(torch, model, recipe=recipe, manifest=inventory, config=config,
tokenizer_sha256=pin, dataset_sha256=release_pin, eos_id=3, pad_id=4,
memory=memory)` takes the same four byte counts as `training_memory` in
`memory`. Provide a reviewed `RunConfig` with the matching model seed and
schedule length. The rate ramps up through the warmup interval and then
decays with a cosine to the configured final ratio. Gradients are divided
by the number of scored edges across all microbatches before global norm
clipping and AdamW.

For the 128-update smoke, sixteen rows of length 512 without padding supply
8,192 non-padding tokens. A batch of fifteen such rows and two half-full
rows has the same exposure. With one complete document in each full row
and two per half-full row, the second batch has 8,173 targets. EOS predicts
nothing. Padding and cross-document transitions have no loss. Choose a
microbatch size and accumulation count whose product matches the row count.
The external sampler must deliver the exact budget, complete documents
and a previously bound `digest(rows)` to `advance(rows,
expected_batch_sha256=pin)`. Repeating arbitrary records to fill a batch
would change exposure and requires a separately reviewed data plan.

## Checkpoint boundary

At scheduled updates, `checkpoint` calls the supplied synchronous
`write(record, weights, moments)` with live tensor views. The writer must
retain immutable copies, bind their digests to the record and persist the
sampler before returning. Only updated weights and their matching model
and tokenizer configuration are needed for inference. The initialization
descriptor alone cannot represent an update.

## Run one checkpoint interval

Start with matched fresh adapters or the [restored pair](dense-checkpoint.md).
Pin the selected sampler boundary independently. After admission, invoke

```python
result = steps.run_to_checkpoint(
    sampler, expected_sampler_sha256=selected_pin,
    writer=lambda state: checkpoint_writer(torch, new_path, sampler_state=state,
                                           max_bytes=authorized_limit),
    observe=save_update, evaluate=validation_digest,
)
```

The driver checks the selected schedule, optimizer configuration, dataset,
special IDs, ordering and cursor before work. Each successful update commits
the corresponding sampler batch. On scheduled evaluation steps the read-only
callback receives the model and update number and returns a lowercase SHA-256
of its retained report. The observer receives one receipt per update.

On the smoke schedule the first call covers 1–64 and the second covers
65–128. Select a fresh checkpoint destination for each call. Preserve both
returned digests. A callback or writer failure may follow a real update or
write. Reconcile retained artifacts and restore a verified boundary into
fresh objects before continuing. This API never submits or retries a job.

The sampler and next-batch digests are external pins. The graph has no
dropout, and FP32 uses no scaler. Restore into a fresh adapter only from
trusted, byte-verified records and tensors. `restore` compares the frozen
recipe, runtime, graph, optimization parameters, sampler and next-batch
identity, then checks moment dimensions, step and finiteness. Discard a
failed adapter. Reconcile any incomplete write before replay. Validate
independent checkpoint observations with `compare_restart`.

The software checks exercised label accounting, warmup and decay,
insufficient-memory refusal, full metadata forward and backward shapes,
and four CPU logit derivatives. Physical updates, optimizer-state storage,
reloading trained weights, exact continuation and throughput remain unverified.
