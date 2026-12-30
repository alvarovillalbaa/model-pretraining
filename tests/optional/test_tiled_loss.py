import math
import unittest

import torch

from model_pretraining.tiled_loss import tiled_loss


class TiledLossTests(unittest.TestCase):
    def test_straddles_target_and_maximum(self):
        matrix = torch.tensor([[2., 4., 7., -3., 1.], [1., -7., 2., 3., 0.],
                               [12., -3., 6., 2., 5.], [3., 9., 7., 0., 1.]], dtype=torch.float64)
        expected = torch.nn.functional.cross_entropy(matrix, torch.tensor([4, -100, 0, 3]),
                                                     reduction="sum").item()
        matrix[1, 0] = float("nan")
        for width in range(1, 6):
            with self.subTest(width=width):
                tiles = ((i, matrix[:, i:i+width]) for i in range(0, 5, width))
                result = tiled_loss(torch, tiles, [4, None, 0, 3], vocab_size=5)
                self.assertEqual(result["count"], 3)
                self.assertAlmostEqual(result["loss_sum"], expected, places=12)
                self.assertAlmostEqual(result["mean_loss"], expected / 3, places=12)

    def test_preserves_denominator_with_large_equal_logits(self):
        matrix = torch.full((2, 13), 1e30)
        value = tiled_loss(torch, [(0, matrix[:, :6]), (6, matrix[:, 6:])], [0, 12], vocab_size=13)
        self.assertAlmostEqual(value["mean_loss"], math.log(13))

    def test_unusable_results_rejected(self):
        good = torch.zeros(2, 2)
        for tiles in ([], [(0, good)], [(0, good), (0, good)], [(0, good), (3, good)],
                      [(0, good.long())], [(0, torch.ones(3, 4))], [(False, good)],
                      [(0, torch.full((2, 4), math.inf))], [(0, torch.ones(2, 5))]):
            with self.assertRaises(ValueError):
                tiled_loss(torch, tiles, [0, 1], vocab_size=4)
        for bad in ([None, None], [False, 1], [-100, 2], [4, 2]):
            with self.assertRaises(ValueError):
                tiled_loss(torch, [(0, good), (2, good)], bad, vocab_size=4)
