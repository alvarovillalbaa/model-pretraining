"""T2. Real smoke sampler and checkpoint binding with an instrumented update double."""

from dataclasses import asdict
from types import SimpleNamespace
import unittest

from model_pretraining import RunConfig, digest
from model_pretraining.dense_sampler import DenseSampler
from model_pretraining.dense_step import DenseSteps
from test_dense_sampler import smoke, documents


class Interval(unittest.TestCase):
    def setUp(self):
        config = RunConfig(batch_size=2, accumulation_steps=8, total_updates=128)
        self.sampler = DenseSampler(documents(), schedule=smoke(), config=config,
                                    dataset_sha256="b" * 64, eos_id=3, pad_id=4)
        self.steps = steps = object.__new__(DenseSteps)
        steps._step, steps._pending, steps._next_pin = 0, False, None
        steps._spec = dict(schedule=smoke(), optimizer=asdict(config), dataset="b"*64, eos=3, pad=4)
        steps._pin = digest(steps._spec)
        steps._model = steps._optimizer = SimpleNamespace(state_dict=lambda: {})
        self.events = []
        self.saved = []

        def advance(rows, *, expected_batch_sha256):
            self.assertEqual(digest(rows), expected_batch_sha256)
            if steps._next_pin is not None:
                self.assertEqual(steps._next_pin, expected_batch_sha256)
                steps._next_pin = None
            steps._step += 1
            return dict(update=steps._step, batch_sha256=expected_batch_sha256, targets=8192-16,
                        evaluation_due=False)

        steps.advance = advance

    def writer(self, state):
        def write(record, weights, moments):
            self.assertEqual(record["sampler_sha256"], digest(state))
            self.assertEqual(record["update"], state["update"])
            self.saved.append(state["update"])
            return digest(record)
        return write

    def drive(self, **kw):
        args = dict(expected_sampler_sha256=self.sampler.sampler_sha256, writer=self.writer,
                    observe=self.events.append)
        return self.steps.run_to_checkpoint(self.sampler, **{**args, **kw})

    def test_each_call_stops_after_one_pinned_boundary(self):
        one = self.drive()
        self.assertEqual(one["targets"], 64 * (8192-16))
        self.assertEqual(one["update"], 64)
        self.assertEqual(self.drive(expected_sampler_sha256=one["sampler_sha256"])["update"], 128)
        self.assertEqual(self.saved, [64, 128])
        self.assertEqual([r["update"] for r in self.events], list(range(1, 129)))
        with self.assertRaises(ValueError):
            self.drive()

    def test_changed_pin_and_dataset_are_preflight_errors(self):
        with self.assertRaises(ValueError):
            self.drive(expected_sampler_sha256="0" * 64)
        self.steps._spec["dataset"] = "c" * 64
        with self.assertRaises(ValueError):
            self.drive()
        self.assertEqual(self.sampler.completed_updates, 0)
        self.assertEqual(self.events, [])

    def test_interruption_forbids_reusing_dirty_objects(self):
        def interrupted(event):
            raise OSError("observer unavailable")
        with self.assertRaises(OSError):
            self.drive(observe=interrupted)
        with self.assertRaises(ValueError):
            self.drive()
        self.assertEqual(self.sampler.completed_updates, 1)
        self.assertEqual(self.saved, [])
