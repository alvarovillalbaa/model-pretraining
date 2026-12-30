"""Schedule and label accounting without tensor runtime or optimizer dispatch."""
import unittest

from model_pretraining.dense_step import cosine_rate, prepare_batch
from model_pretraining import RunConfig


class DenseUpdateTests(unittest.TestCase):
    def test_lr(self):
        config = RunConfig(learning_rate=.001, warmup_updates=4, total_updates=128, final_lr_ratio=.1)
        self.assertAlmostEqual(cosine_rate(config, 1), .00025)
        self.assertAlmostEqual(cosine_rate(config, 4), .001)
        self.assertAlmostEqual(cosine_rate(config, 66), .00055)
        self.assertAlmostEqual(cosine_rate(config, 128), .0001)
        for value in (0, 129, True):
            with self.assertRaises(ValueError):
                cosine_rate(config, value)

    def test_complete_row_and_padding(self):
        schedule = {"global_batch_tokens": 8192, "sequence_length": 512}
        full = [66]*511 + [3]
        half = [65]*127 + [3, 65] + [66]*126 + [3] + [4]*256
        batch, count = prepare_batch([full]*15 + [half]*2, schedule, eos_id=3, pad_id=4)
        self.assertEqual(len(batch), 17)
        self.assertEqual(count, 8192 - 19)
        self.assertEqual(batch[-1][1][126:130], (3, -100, 66, 66))
        self.assertTrue(all(x == -100 for x in batch[-1][1][255:]))
        half[0] = 90
        self.assertEqual(batch[-1][0][0], 65)

    def test_reject_incomplete_or_excess(self):
        full = [65]*511 + [3]
        schedule = {"global_batch_tokens": 8192, "sequence_length": 512}
        for rows in ([full]*15, [full]*17, [full[:-1]]*16, [[65]*512]*16,
                     [[4]*512]*16, [[65, 4, 3] + [4]*509]*16):
            with self.assertRaises(ValueError):
                prepare_batch(rows, schedule, eos_id=3, pad_id=4)
