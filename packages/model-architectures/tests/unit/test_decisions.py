import copy
import math
import unittest

from model_architectures import decisions as d


def estimate(spans, q):
    return {"logits": {o["id"]: 0 for o in q["options"]},
            "evidence": [s["id"] for s in spans], "predicted_gain": 0.1}


class DecisionTest(unittest.TestCase):
    def setUp(self):
        self.case = d.revision_case("opaque", before=2, after=5)

    def test_numeric_counterfactual_and_missing_fact(self):
        run = d.load(d.rule_artifact())
        for value, label in ((1, "decrease"), (2, "same"), (5, "increase"), (None, "unknown")):
            answer = run(d.revision_case("c", before=2, after=value), {})["answers"][0]
            self.assertEqual(answer["chosen"], label)
            self.assertFalse(answer["abstained"])
            self.assertAlmostEqual(sum(answer["probabilities"]), 1.0)
        with self.assertRaises(ValueError):
            d.load(d.rule_artifact() + b" ")

    def test_order_and_isolation(self):
        run = d.load(d.rule_artifact())
        expected = run(self.case, {})["answers"][0]
        questions = self.case["questions"]
        questions[0]["options"].reverse()
        questions.insert(0, dict(questions[0], id="other"))
        actual = run(self.case, {})["answers"]
        self.assertEqual([a["question_id"] for a in actual], ["other", "duration"])
        self.assertEqual(actual[1]["probabilities"], list(reversed(expected["probabilities"])))
        self.assertEqual(actual[1]["chosen"], expected["chosen"])
        self.assertEqual(d.decide(self.case, first_pass=estimate)["answers"][0]["chosen"], "decrease")

    def test_explicit_abstention_and_invalid_outputs(self):
        result = d.decide(self.case, first_pass=estimate, abstain_below=0.3)
        answer = result["answers"][0]
        self.assertIsNone(answer["chosen"])
        self.assertTrue(answer["abstained"])
        for bad in ({"evidence": ["missing"]}, {"chosen": "unknown"}, {"abstained": False},
                    {"probabilities": [0.25] * 3}, {"probabilities": [0.3] * 4},
                    {"probabilities": [0.25] * 3 + [math.nan]}):
            with self.assertRaises(ValueError):
                d.validate_response(self.case, dict(result, answers=[dict(answer, **bad)]))

    def test_duplicate_option_policy(self):
        for change in ({"id": "increase"}, {"text": " InCrEaSe "}, {"text": ""}):
            bad = copy.deepcopy(self.case)
            bad["questions"][0]["options"][1].update(change)
            with self.assertRaises(ValueError):
                d.validate_request(bad)

    def test_signed_gains_and_holdout_protection(self):
        args = dict(split="train", fold="a", fitted_folds=["b", "c"])
        self.assertAlmostEqual(d.signed_gain(0.25, 0.5, **args), math.log(2))
        self.assertAlmostEqual(d.signed_gain(0.5, 0.25, **args), -math.log(2))
        for edit in ({"split": "confirmation"}, {"fold": "b"}, {"fitted_folds": []}):
            with self.assertRaises(ValueError):
                d.signed_gain(0.1, 0.9, **dict(args, **edit))

    def test_gain_threshold_and_per_question_cap(self):
        def refined(spans, q):
            self.assertEqual([s["id"] for s in spans], ["before"])
            return estimate(spans, q)

        self.case["questions"].append(dict(self.case["questions"][0], id="other"))
        for policy, threshold, penalty, expected in [
                ("never", 0, 0, False), ("always", 0, 0, True), ("fixed", 0, 0, True),
                ("gain", 0, 0.1, False), ("gain", 0, 0.09, True), ("random", 1, 0, True),
                ("random", 0, 0, False), ("uncertainty", 0.75, 0, True)]:
            result = d.decide(self.case, first_pass=estimate, refine=refined, policy=policy,
                              penalty=penalty, threshold=threshold)
            self.assertEqual([a["refined"] for a in result["answers"]], [expected] * 2)

        with self.assertRaises(ValueError):
            d.decide(self.case, first_pass=estimate, refine=lambda _, q: estimate(self.case["spans"], q),
                     policy="always")

    def test_group_disjointness_and_order_stability(self):
        keys = ["train", "calibration", "development", "confirmation", "replication"]
        cases = [{"split": k, "case_id": k, "source_id": k, "template_id": k,
                  "lineage_id": k, "state_id": k} for k in keys]
        self.assertEqual(d.split_manifest(cases), d.split_manifest(reversed(cases)))
        for key in ("source_id", "state_id", "template_id", "lineage_id", "case_id"):
            with self.assertRaises(ValueError):
                d.split_manifest([*cases[:-1], dict(cases[-1], **{key: "train"})])


if __name__ == "__main__":
    unittest.main()
