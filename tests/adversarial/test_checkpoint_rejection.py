"""T2 authored malformed checkpoints; no external targets or production data."""

import copy
import hashlib
import unittest

from model_pretraining import ObjectiveResult, RunConfig, Trainer, canonical, inspect_checkpoint


class CheckpointRejectionTests(unittest.TestCase):
    def setUp(self):
        self.run = Trainer((0.25,), [{"id": "a", "payload": 1}],
            lambda p, b, r: ObjectiveResult(p[0]**2, 1, (2*p[0],)),
            config=RunConfig(), context={"backend": "authored/v1", "backend_package_sha256": "b"*64,
                                        "model_config": {"parameters": 1},
                                        "tokenizer": {"revision": "none/v1", "sha256": "a"*64}})
        self.run.advance(3)
        raw = self.run.checkpoint_bytes()
        self.body = inspect_checkpoint(raw, expected_sha256=hashlib.sha256(raw).hexdigest())

    def reject(self, payload):
        raw = canonical(payload)
        with self.assertRaises(ValueError): inspect_checkpoint(raw, expected_sha256=hashlib.sha256(raw).hexdigest())

    def test_omitting_any_state_field_fails_closed(self):
        for key in self.body["state"]:
            bad = copy.deepcopy(self.body); del bad["state"][key]
            with self.subTest(missing=key): self.reject(bad)

    def test_inconsistent_progress_and_sampling_reject(self):
        changes = {"adam_step": 0, "schedule_step": 0, "sampler_cursor": 0,
                   "sampler_order": [True], "pending_microbatches": 0,
                   "examples_seen": 0, "accum_weight": 0, "objective_weight_seen": 0,
                   "adam_v": [-1.0], "parameters": [True]}
        for field, value in changes.items():
            bad = copy.deepcopy(self.body); bad["state"][field] = value
            with self.subTest(field=field): self.reject(bad)

    def test_pending_and_completed_objective_counts_have_separate_bounds(self):
        self.assertEqual(self.body["state"]["micro_step"], 3)
        self.assertEqual(self.body["state"]["pending_microbatches"], 1)
        for pending, total, diagnostic in ((1_000_001, 1_000_003, "pending objective count"),
                                             (2, 3, "completed objective count"),
                                             (1, 2_000_002, "completed objective count")):
            with self.subTest(pending=pending, total=total):
                bad = copy.deepcopy(self.body)
                bad["state"].update(accum_weight=pending, objective_weight_seen=total)
                raw = canonical(bad)
                with self.assertRaisesRegex(ValueError, diagnostic):
                    inspect_checkpoint(raw, expected_sha256=hashlib.sha256(raw).hexdigest())

    def test_first_accumulation_matches_cumulative_counts_and_loss(self):
        run = Trainer((0.25,), [{"id": "a", "payload": 1}],
                      lambda *_: ObjectiveResult(-2.0, 2, (1.0,)),
                      config=RunConfig(accumulation_steps=3), context=self.body["identity"]["caller"])
        run.advance(2)
        checkpoint = run.checkpoint_bytes()
        body = inspect_checkpoint(checkpoint, expected_sha256=hashlib.sha256(checkpoint).hexdigest())
        self.assertEqual((body["state"]["accum_weight"], body["state"]["loss_sum_seen"]), (4, -4.0))
        for changed, diagnostic in (({"accum_weight": 1}, "pending objective count"),
                                    ({"objective_weight_seen": 5}, "completed objective count"),
                                    ({"loss_sum_seen": -3.0}, "loss sums differ before the first update")):
            with self.subTest(changed=changed):
                bad = copy.deepcopy(body)
                bad["state"].update(changed)
                raw = canonical(bad)
                with self.assertRaisesRegex(ValueError, diagnostic):
                    inspect_checkpoint(raw, expected_sha256=hashlib.sha256(raw).hexdigest())

    def test_maximum_counts_and_signed_loss_resume_after_the_first_update(self):
        kwargs = {"initial_parameters": (0.25,), "records": [{"id": "a", "payload": 1}],
                  "objective": lambda *_: ObjectiveResult(-1e6, 1_000_000, (1e6,)),
                  "config": RunConfig(accumulation_steps=3), "context": self.body["identity"]["caller"]}
        run = Trainer(**kwargs)
        run.advance(4)
        state = run.state
        self.assertEqual((state["accum_weight"], state["objective_weight_seen"]), (1_000_000, 4_000_000))
        self.assertEqual((state["accum_loss_sum"], state["loss_sum_seen"]), (-1e6, -4e6))
        checkpoint = run.checkpoint_bytes()
        resumed = Trainer.restore(checkpoint, expected_sha256=hashlib.sha256(checkpoint).hexdigest(), **kwargs)
        self.assertEqual(resumed.advance(2), run.advance(2))
        self.assertEqual(resumed.checkpoint_bytes(), run.checkpoint_bytes())

    def test_rng_shape_types_and_range_are_strict(self):
        for value in ([3, [], None], [True, [0]*625, None], [3, [0]*624+[625], None]):
            bad = copy.deepcopy(self.body); bad["state"]["model_rng"] = value
            self.reject(bad)

    def test_zero_effective_generator_rejects_both_checkpoint_versions(self):
        for version in ("v1", "v2"):
            for field in ("model_rng", "sampler_rng"):
                for first_word in (0, 2**31 - 1):
                    for cursor in (0, 624):
                        with self.subTest(version=version, field=field, first_word=first_word, cursor=cursor):
                            bad = copy.deepcopy(self.body)
                            if version == "v1":
                                bad["schema"] = "training-checkpoint/v1"
                                del bad["identity"]["schedule_rule"]
                            # A cursor or a cached Gaussian contributes no generator state bits.
                            bad["state"][field] = [3, [first_word] + [0] * 623 + [cursor], 0.25]
                            raw = canonical(bad) + b"\n"
                            with self.assertRaisesRegex(ValueError, "all-zero generator state"):
                                inspect_checkpoint(raw, expected_sha256=hashlib.sha256(raw).hexdigest())

    def test_sampler_cannot_carry_a_gaussian_cache(self):
        bad = copy.deepcopy(self.body)
        bad["state"]["sampler_rng"][2] = 0.25
        raw = canonical(bad)
        with self.assertRaisesRegex(ValueError, "sampler RNG cannot retain a Gaussian"):
            inspect_checkpoint(raw, expected_sha256=hashlib.sha256(raw).hexdigest())

    def test_unknown_schema_and_fields_reject(self):
        for field, value in (("schema", "training-checkpoint/v0"), ("extra", "ignored?")):
            bad = copy.deepcopy(self.body); bad[field] = value; self.reject(bad)

    def test_schedule_rule_must_match_the_checkpoint_schema(self):
        missing_rule = copy.deepcopy(self.body)
        del missing_rule["identity"]["schedule_rule"]
        self.reject(missing_rule)
        wrong_rule = copy.deepcopy(self.body)
        wrong_rule["identity"]["schedule_rule"] = "other/v1"
        self.reject(wrong_rule)
        unexpected_rule = copy.deepcopy(self.body)
        unexpected_rule["schema"] = "training-checkpoint/v1"
        self.reject(unexpected_rule)

    def test_duplicate_json_and_bad_content_hash_reject(self):
        raw = b'{"schema":"training-checkpoint/v1","schema":"other"}'
        with self.assertRaises(ValueError): inspect_checkpoint(raw, expected_sha256=hashlib.sha256(raw).hexdigest())
        raw = self.run.checkpoint_bytes()
        with self.assertRaises(ValueError): inspect_checkpoint(raw, expected_sha256="0"*64)


if __name__ == "__main__": unittest.main()
