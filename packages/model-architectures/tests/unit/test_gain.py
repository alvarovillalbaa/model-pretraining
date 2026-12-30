"""T2. Closed form ridge on two symmetric points with opposite gains."""

from types import SimpleNamespace
import math
import unittest

from model_architectures import decisions, gain


class GainTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(case_id=name, features=[x], fold=name, fitted_folds=[other], split="train",
                          first_probability=first, refined_probability=second)
                     for name, other, x, first, second in (("a", "b", -1, .5, .25), ("b", "a", 1, .25, .5))]

    def solver(self, features, targets, *, ridge, fit_intercept):
        self.assertEqual(features, [(-1,), (1,)])
        self.assertAlmostEqual(targets[0], -math.log(2))
        self.assertAlmostEqual(targets[1], math.log(2))
        return SimpleNamespace(fit=lambda: SimpleNamespace(coefficients=[targets[1]/(1 + ridge)], intercept=0.))

    def test_decision_is_made_before_refinement(self):
        gate = gain.fit(self.rows, ridge=1, least_squares=self.solver)
        self.assertAlmostEqual(gate.predict([1]), math.log(2) / 2)
        case = decisions.revision_case("c1", before=4, after=6)
        for value in (1, -1):
            first = gate.route(decisions._duration, lambda *args: [value])
            output = decisions.decide(case, first_pass=first, refine=decisions._duration,
                                      policy="gain", span_cap=2)
            self.assertEqual(output["answers"][0]["refined"], value == 1)

    def test_no_holdout_repeated_case_or_in_fold_prediction(self):
        for change in ({"split": "test"}, {"case_id": "b"}, {"fold": "b"}, {"features": [True]},
                       {"fitted_folds": ["c"]}, {"first_probability": 0}):
            with self.assertRaises(ValueError):
                gain.fit([{**self.rows[0], **change}, self.rows[1]], ridge=1, least_squares=self.solver)
