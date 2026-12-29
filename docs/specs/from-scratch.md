# From-scratch pretraining program

[Pretraining contract](README.md) · [Shapes and routing](https://github.com/alvarovillalbaa/model-architectures/blob/main/docs/specs/family.md) · [Training and serving roadmap](https://github.com/alvarovillalbaa/ai-lab/blob/main/docs/research/training-factory/README.md) · [Decision model](https://github.com/alvarovillalbaa/model-architectures/blob/main/docs/specs/decision-model.md) · [Post-training](https://github.com/alvarovillalbaa/model-posttraining/blob/main/docs/specs/method-discovery.md)

**Active plan from 2026-12-26.** All five targets start from random initialization. The first is a full 300M-class model. Shorten runs and contexts for debugging while retaining the approved parameter count. Only the original historical projections use the previous size ladder. Adaptation, upcycling from trained weights and continued pretraining need distinct lineage and cannot substitute for a from-scratch milestone.

## Order of work

| ID | Primary design | First question | Illustrative full exposure | Evidence required to advance |
|---|---|---|---:|---|
| lab-300m | Dense reference, 2,048 context after the short smoke | Which licensed mix minimizes validation loss and improves held-out tasks per compute unit? | 6B tokens | Restart parity, uncontaminated data, export parity, measured throughput, sustained loss curve |
| lab-1b | Dense GQA, 4,096 context | Do selected data and schedule transfer? Compare full attention to a predeclared local/global window ablation | 20B | Report domain loss, long-context recall and memory. Preserve a full-attention reference for both discovery tracks |
| lab-3b | Causal depth routing | Is there a quality-preserving compute saving after routing and cache costs? | 60B | Prefix-invariance proof by tests, matched dense pilot and routed-layer utilization |
| lab-7b | Eight experts per FFN | Does conditional FFN capacity beat dense training or create communication and load bottlenecks? | 140B | Compare top-1 and top-2, dropped tokens, load balance and measured accelerator hours at equal quality |
| lab-32b | Expert and depth routing | Do the mechanisms remain complementary at scale and under serving load? | 640B | Smaller factorial validation, measured memory and interconnect plan, recovery rehearsal, explicit run allocation and independent evaluation |

Exposures are comparison scenarios using 20 tokens per nominal parameter. They are **neither commitments nor optimal budgets**. See [training scaling](https://arxiv.org/abs/2203.15556) and [inference-aware scaling](https://arxiv.org/abs/2401.00448). Sparse topologies, data repetition, task quality and expected serving volume can change the best allocation. Log unique tokens, repeated tokens, packed padding and realized expert-token counts separately.

### Gate 0 · establish the executable path

- [ ] Bind the [model](https://github.com/alvarovillalbaa/model-architectures), [tokenizer](https://github.com/alvarovillalbaa/model-tokenizers) and [data](https://github.com/alvarovillalbaa/model-data) by immutable artifact and license. Use a pinned 65,536-entry vocabulary for the first shape family. Deduplicate across train, dev, calibration and sealed families before packing. Record ordered shard hashes and source, language and domain weights.
- [ ] Verify shapes and unique parameter count without allocating full optimizer state. Check memory headroom for weights, optimizer, gradients, activations, temporary buffers and checkpoints. If the machine is insufficient, leave the 300M hardware run pending. Operator-level numerical tests may proceed.
- [ ] Implement packed next-token loss with document-boundary and padding masks. Verify label shift and EOS accounting by hand on an authored batch. Pin deterministic seed streams, worker count and precision. Run a small numerical reference before mixed precision. Keep output tied to the embedding matrix.
- [ ] For the 300M engineering check, use 128 updates at 8,192 non-padding tokens per update with length 512, totaling 1,048,576 tokens. Save at 64 and 128. Compare continuous and interrupted runs including next batch IDs, RNG states, optimizer moments, scheduler, gradient scaler, accumulation position, token cursor, loss and fixed-prompt logits. Use exact equality where deterministic, otherwise record a numerical tolerance before execution.
- [ ] Reload in an independent consumer, verify logits, generation and failure on a mismatched tokenizer. Record peak memory, energy where available, tokens/s, checkpoint time, failures and raw cost. A short declining loss does not establish language quality.

### Gate 1 · compare recipes cheaply

Use a separate 300M pilot of 2,048 updates × 65,536 tokens (134,217,728 tokens), evaluating every 128 and checkpointing every 256 updates. Treat this as a feasibility budget. Adjust downward in steps if required. Pre-register learning rate candidates, clipping, warmup fraction and schedule. Start with AdamW and a fixed warmup plus cosine reference. Compare three mixes at fixed token exposure, then two schedules on the winning mix. Hold tokenizer, architecture and validation constant. Include multiple initialization and sampling seeds for finalists. Measure validation by domain, bits per byte, calibration and downstream usefulness.

Repeat depth, expert and combined mechanism probes on an approved smaller tier of at least 300M before larger commitments. Each size starts from a new seed with the selected recipe. A 1B run does not inherit 300M weights. Archive a clean base and report before any instruction tuning. Compare architecture at matched tokens and separately at matched measured compute, including routed work. Equal model size alone does not control training cost.

### Gate 2 · authorize one scale at a time

1. On the proposed hardware, measure a representative warm run including data loading, checkpoint and evaluation. Forecast elapsed hours as `tokens / (measured aggregate tokens per second × 3,600)` plus separately timed overhead. GPU-hours equal elapsed hours times allocated GPUs. Report interruption risk and a conservative cost envelope including storage, egress, teacher and failed trials.
2. Use `6 × parameters × training tokens` only as a rough dense projection. For sparse models show active and total proxies alongside profiler evidence. Do not equate the active count with realized FLOPs or wall time. Document optimizer sharding, tensor/expert parallelism and topology only when justified by the measured bottleneck.
3. Scale through 1B, 3B, 7B and 32B only with a passing predecessor and an explicit compute allocation. Repeat recovery and load tests at each scale. Halt for numerical instability, unsupported routing, data contamination, unknown rights, inability to resume or a projected cap breach. Keep the failed run and its cost in the ledger.
4. Deliver immutable base weights, model config, tokenizer and data references, run card, per-slice results, failures, costs and independent loader test. The [serving adapter](https://github.com/alvarovillalbaa/model-serving/blob/main/docs/specs/decision-runtime.md) and [external benchmark](https://github.com/alvarovillalbaa/inference-benchmarks/blob/main/docs/specs/decision-workload.md) evaluate the same revision. Transfer, distillation and post-training retain their own parent IDs. A checkpoint does not grant release rights.
