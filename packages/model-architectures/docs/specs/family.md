# Five from-scratch model sizes

[Contract](README.md) · [Training stages](https://github.com/alvarovillalbaa/model-pretraining/blob/main/docs/specs/from-scratch.md) · [Integrated plan](https://github.com/alvarovillalbaa/ai-lab/blob/main/docs/research/training-factory/README.md) · [Decision research](decision-model.md)

**Design proposal, 2026-12-26.** Five nominal sizes only. The first implementation constructs the full **300M** dense model. For rapid checks, shorten batches and sequences, exercise isolated tensor operators or perform shape analysis. Never train a reduced-width language model as a shortcut. Every from-scratch candidate must reach 300,000,000 unique trainable parameters at initialization. Validate exact tensor totals against its manifest before dispatch. Nominal labels are decimal billions or millions. Proposed tolerance is ±1% with the hard minimum taking precedence.

## Shapes worth testing first

All rows start from random weights. Assume a shared 65,536-entry vocabulary, tied input/output matrix, RoPE, two RMSNorm scales per layer and one final scale, bias-free projections, head width 128, [GQA](https://arxiv.org/abs/2305.13245) and SwiGLU. F is the **sum** of FFN intermediate widths per layer. With eight experts use F/8 in each expert. The top-1 router is a hypothesis, with top-2 as a separate comparator. All layers of the expert variants have an MoE FFN. Extra heads and biases require a revised count.

| ID | Architecture | Layers | Width | Q/KV heads | F | Depth-routed layers | Total parameters | Expected active proxy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| lab-300m | Dense | 20 | 1,024 | 8/2 | 2,944 | 0 | 300,459,008 | 300,459,008 |
| lab-1b | Dense | 20 | 2,048 | 16/4 | 5,376 | 0 | 1,004,619,776 | 1,004,619,776 |
| lab-3b | Mixture of Depths | 28 | 3,072 | 24/6 | 8,192 | 24 | 2,976,107,520 | 1,786,948,608 |
| lab-7b | Mixture of Experts | 36 | 4,096 | 32/8 | 11,776 | 0 | 6,989,189,120 | 2,431,029,248 |
| lab-32b | MoE + MoD | 62 | 6,144 | 48/12 | 22,528 | 42 | 32,002,418,688 | 6,402,766,848 |

### Recompute the estimates

```python
def counts(L, d, kv_heads, F, experts=1, top_k=1, routed=0, participation=0.5):
    shared = (65_536 + 1) * d
    attention_norms = 2*d*d + 2*d*(128*kv_heads) + 2*d
    expert_gate = d*experts if experts > 1 else 0
    depth_gates = routed*d
    block = attention_norms + expert_gate + 3*d*F
    used = attention_norms + expert_gate + 3*d*(F//experts)*top_k
    total = shared + L*block + depth_gates
    active = shared + (L-routed*(1-participation))*used + depth_gates
    return total, active
```

Count tied embeddings once and treat the full vocabulary readout as active per predicted token. Count each scalar depth gate even when the block is bypassed. Target participation on routed blocks is 50%. The active proxy excludes attention over prior tokens, dispatch, padding, communication and memory stalls. Many tokens in a batch can collectively touch every expert. Parameter sparsity alone gives no latency guarantee.

## What changes at each size

| Stage | Comparison | Falsification or implementation check |
|---|---|---|
| 300M | Reference against a single changed factor, initially data mix | Inspect tensor count, initialization, seed, logits, shifted labels, tied gradients, export and cache parity. Block NaNs, future-token dependence or resume drift |
| 1B | Reproduce the dense scaling baseline. Compare full attention to a predeclared local/global window schedule with the same weights budget | Measure long-range evidence recall at fixed memory. Keep the dense reference even if the variant wins |
| 3B | Depth routing in layers 3–26 inclusive, numbering from 1. Compare fixed alternating skips, dense, and learned causal routing | Gate using token-local prefix information and a frozen threshold calibrated on training data. Ensure identical routing of any shared prefix even when its suffix changes. Compare cached and uncached decoding. Log per-layer acceptance, cache positions and actual executed work |
| 7B | Eight FFN experts per block. Compare all-dense, top-1 and top-2 with the same exposure and separately at matched compute | Record utilization per expert, imbalance, auxiliary loss, dropped tokens, padding, all-to-all time and memory. Require explicit overflow behavior. Report batch-one latency |
| 32B | Depth routing in layers 11–52 inclusive over the MoE backbone. Test dense, depth only, experts only and both initially at 300M or 1B scale | Demonstrate an interaction beyond either single technique and avoid collapse. Test route stability, distributed replay and serving compatibility before scaling. A large dense control may remain unmeasured. Label that comparison unresolved |

For scaled-down mechanism tests, use the same nominal 300M or 1B backbone, partition F into equal experts, choose a predeclared subset of interior layers and recount. Do not silently add an extra size. Any unsupported kernel, missing route evidence or unverified weight conversion blocks deployment claims.

[Mixture-of-Depths](https://arxiv.org/abs/2404.02258) and [Mixtral](https://arxiv.org/abs/2401.04088) are prior art. A sequence-wide top-k depth decision could depend on later tokens. This proposal explicitly requires causal execution for language modeling. Combining expert and depth routing by itself is insufficient evidence of novelty.
