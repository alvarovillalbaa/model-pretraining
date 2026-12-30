# Independent typed decisions

Last updated: 2026-12-26

The [research plan](https://github.com/alvarovillalbaa/model-architectures/blob/cf29391619576e67ba612c64bc9c93d54021fa1a/docs/specs/decision-model.md)
separates a decision from a refusal to act. This local contract implements
an analytic baseline, signed supervision and a linear gain estimator.
Its synthetic checks establish no scientific advantage.

## Analytic task and frozen identities

`revision_case(id, before=2, after=5)` produces two integer duration spans
and the closed `duration-change/v1` dictionary. Each duration ranges from
zero to one billion days. Compare after against before for increase, decrease
or same. A missing duration produces the valid label `unknown`. Gold labels
stay outside the request. The deterministic baseline gives its selection a
logit of four and every other label zero. Its confidence is
`exp(4) / (exp(4) + 3)`, an authored value with no empirical calibration.
An independent scorer should count each scheduled question, score exact ID
matches, and preserve failures and unauthorized abstentions in the denominator.

Before creating variants, use `split_manifest` with assigned `case_id`,
`state_id`, `lineage_id`, `source_id`, `template_id` and `split`. The
five splits are train, calibration, development, confirmation and replication.
The function rejects cross-partition ownership in any grouping dimension.
Pin the resulting SHA-256 IDs before opening outcomes. These IDs bind supplied
assignments only. They cannot establish provenance or license rights on their own.

## Decision and routing contract

```python
from model_architectures import decisions

case = decisions.revision_case("c1", before=2, after=5)
rule = decisions.load(decisions.rule_artifact())
result = rule(case, {})
assert result["answers"][0]["chosen"] == "increase"
gain = decisions.signed_gain(0.5, 0.25, split="train", fold="a", fitted_folds=["b"])
assert gain < 0
```

`decide` sends each callback deep copies of visible spans and just one question,
sorting options by ID. Readouts supply logits keyed by option ID, a ranked list
of distinct visible evidence IDs and a predicted signed gain. The request
accepts up to 32 questions and 16 options per question. Duplicate IDs or
case-folded whitespace-normalized option texts fail. Responses return the
original question and option order. Ties use lexical ID order. Abstentions
have a null choice and preserve the distribution. No padding or silent
truncation enters the text contract.

Policies include never, always, fixed first spans, per-question deterministic
random draws, uncertainty `1 − max(p)` and signed gain strictly above an
explicit cost penalty. Use stable request IDs for paired random draws.
The second read receives at most `span_cap` local spans. Empty selections
skip refinement. Train-only signed targets use `log(p_refined) − log(p_first)`
on the gold class and exclude examples from a fitted fold. The caller must
verify that fit records are genuine and select thresholds on calibration
families. The analytic callback is neither a licensed neural comparator nor
a substitute for held-out testing.

## Fit a refinement gate

Supply a least-squares factory compatible with the `LeastSquares` class
from ML Foundations. The caller selects the solver and records its version.

```python
from model_architectures import decisions, gain

gate = gain.fit(rows, ridge=0.1, least_squares=LeastSquares)
read = gate.route(first_pass, features)
result = decisions.decide(request, first_pass=read, refine=refine,
                          policy="gain", penalty=0.02, span_cap=2)
```

Each row contains a distinct `case_id`, `split="train"`, its `fold`,
the other `fitted_folds` used for prediction, 1–32 numeric `features` and
the gold-class `first_probability` and `refined_probability`. Use 2–4,096
paired examples across at least two folds. Fit an intercept and positive
ridge penalty. Retain the training digest, coefficients and intercept.

At inference `features(spans, question, initial)` must return only the
same visible first-pass features in training order. A drop in probability
from 0.75 to 0.25 contributes −log(3) to the target. An equal improvement
in the opposite direction contributes log(3). A second read runs only if
predicted gain exceeds the selected penalty and evidence is available.
Validate fold provenance, label isolation and calibration separately.
