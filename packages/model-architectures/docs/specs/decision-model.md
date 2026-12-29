# Discovery A · Faster decisions with a lower cost per correct answer

[Model family](family.md) · [Pretraining](https://github.com/alvarovillalbaa/model-pretraining/blob/main/docs/specs/from-scratch.md) · [Runtime](https://github.com/alvarovillalbaa/model-serving/blob/main/docs/specs/decision-runtime.md) · [Workload and primary gates](https://github.com/alvarovillalbaa/inference-benchmarks/blob/main/docs/specs/decision-workload.md) · [Codex goal A](https://github.com/alvarovillalbaa/research-controller/blob/main/docs/specs/discovery-goals.md) · [Program](https://github.com/alvarovillalbaa/ai-lab/blob/main/docs/research/training-factory/README.md)

**Open research question.** Can a learned model choose *which evidence to revisit for each question* while answering several questions about the same input, improving unseen-task quality, p95 completion latency and total cost per correct decision simultaneously? This design could fail. A faster kernel or a different quantizer is a useful systems result and must be attributed separately.

## Starting point and prior work

[TypeSafe's introduction](https://docs.typesafe.ai/introduction) describes typed outputs and independent questions against shared state. [The Jev announcement](https://typesafe.ai/blog/introducing-system-one-models-and-jev) discusses parallel sampling and reinforcement learning for calibrated decisions. Its commercial figures use the vendor's workloads. They establish neither a reproducible architecture nor a target speedup for our hardware. Use independently authored tasks and permitted models. Exclude TypeSafe services and outputs from the experiment under [MCA 3.3](https://typesafe.ai/legal/mca). A well-typed answer can still be false.

| Closest known work | Required control or consequence |
|---|---|
| [AnyJev](https://arxiv.org/abs/2610.00831) | Read normalized option logits from an existing permitted model. Include label permutation and calibration costs |
| [Narrow Decision Models](https://arxiv.org/abs/2610.25553) and [Verdict-MQ](https://github.com/LEC-AI/verdict) | Shared state, masked questions and permutation behavior are established ideas. Compare a static multi-query encoder with identical state and a question-conditioned cross-encoder |
| [Value-of-information routing](https://arxiv.org/abs/2612.21516) and [FrugalGPT](https://arxiv.org/abs/2305.05176) | Compare a cascade or confidence threshold at equal budget. Estimate correction and regression separately |
| [TypedBench](https://arxiv.org/abs/2610.11392) and [Fast Models, Slow Evidence](https://arxiv.org/abs/2610.02267) | Pre-register wording changes, cost asymmetry, option reversals and the entire downstream path |

Before each candidate, search for closer work on multi-query encoders, late interaction, conditional refinement, early exit, adaptive token selection and calibration. Store dated search strings, cited passages by location, nearest implementation, overlap and the one mechanism still untested. If precedents cover it, reproduce or replace the hypothesis.

## Model experiment

1. **Start at 300M.** Share a trunk across the input text. Represent every question and its options with shared projection weights, independent masks and logical positions. Return probabilities over a closed set, an optional ordinal distribution, supporting span IDs and a separate abstention action. Bind a versioned label dictionary. For example, given two delivery clauses, classify whether time increased, decreased, stayed fixed or is unresolvable, and select evidence. A deterministic validator checks span membership.
2. **Control capacity.** Use the [300M shape](family.md) as a starting budget. Count any new heads, removed layers, untied weights and router parameters explicitly. Keep new random initializations above the floor and within the nominal band, including encoder variants. A bidirectional encoder requires a separate masked or denoising objective and random initialization. A reused causal checkpoint with new heads is a transfer experiment. Report those lineages separately.
3. **Hypothesis A1.** A first pass estimates an answer, uncertainty and evidence locations. For each question, estimate the expected reduction in proper scoring loss from a second, question-conditioned read of a small subset of visible spans. Use new train-only, out-of-fold paired observations of both passes. Train on signed gains so harmful rereads matter. Never use final-test correctness for routing.
4. **Allocate compute.** Compare no reread, every question, random matched work, uncertainty threshold, fixed top spans and a learned gain threshold. A learned model must justify its own overhead. Fix caps per question for the independent-output contract. A globally shared cap that changes one answer when another question is added is a different product and must be tested separately.
5. **Hypothesis A2 if A1 fails.** Test two fixed evidence summaries per span, one for quantities and one for semantic changes, and query-conditioned residual readout. Match parameters and work to one wider summary. If savings vanish on long inputs or unseen option sets, retain the negative result and propose another mechanism.

A possible first training signal for the refinement gate follows. Fit thresholds on calibration families only. Costs are observed on the selected hardware and converted into loss units with preregistered multipliers.

```python
gain_target = log_loss(first_pass, gold) - log_loss(refined, gold)  # training only
penalty = latency_weight * extra_ms + cost_weight * extra_cost
reread = predicted_gain > penalty  # inference uses estimated costs and no gold
```

Train state and option encoders with verified labels and a proper scoring loss. Train the gain predictor on disjoint folds. Use temperature calibration as a control. Compare the learned selection to a nondeployable oracle only to bound remaining upside. If a static cross-encoder wins after including selection, report that. If the oracle has negligible upside, change the problem decomposition before training another router.

## Planned milestones and rejection checks

- [ ] **A0.** Publish a task generator specification, immutable split IDs and scoring contract. Verify probability normalization, abstention semantics, invalid evidence handling, duplicate option policy and deterministic ordering with analytic fixtures.
- [ ] **A1.** Reproduce the strongest licensed baselines. Match retained input after truncation. Log the full cost of every additional forward pass, fallback and CPU step.
- [ ] **A2.** Verify permutation equivariance after mapping probabilities back to option IDs, independence when unrelated questions are added, and invariance to padding. Perturb a decisive number or negation and require the answer to change accordingly. Flag identical probabilities on contradicting cases.
- [ ] **A3.** Compare the learned architecture with and without refinement on identical weights where possible. Repeat at equal training exposure and equal measured compute separately. Separate architecture, loss, post-training, precision and runtime effects. Use a fixed established training method while testing the new model.
- [ ] **A4.** Freeze candidate, evaluator and serving stack. Run [independent confirmation](https://github.com/alvarovillalbaa/inference-benchmarks/blob/main/docs/specs/decision-workload.md) from a clean checkout, then replicate on a fresh population. Repeat at 1B before claiming scaling. Record negative outcomes and continue the [goal loop](https://github.com/alvarovillalbaa/research-controller/blob/main/docs/specs/discovery-goals.md) with another falsifiable idea.

Limit claims to the tested inputs. Open-ended writing and multi-step reasoning need independent tests. Report any gain restricted to a narrow decision class precisely.
