"""Tiny synthetic controls for causal response loss, independent of external fixture files."""
import math
import unittest

from model_pretraining.reference import packed_targets
from model_pretraining.response_loss import compare, response_loss


class ResponseLoss(unittest.TestCase):
    def setUp(self):
        self.batch = dict(tokens=[[1, 0, 2, 2], [1, 2, 2, 2]], lengths=[3, 2],
                          response=[[False, True, True, False], [False]*4],
                          logits=[[[0, 0, 0], [0, 0, math.log(2)], [4, 3, 2], [0]*3], [[0]*3]*4],
                          vocab_size=3, eos_id=2, pad_id=2)

    def test_once_shifted_incoming_eos(self):
        result = response_loss(**self.batch)
        self.assertEqual(result["targets"], [[0, 2, None, None], [None]*4])
        self.assertEqual(result["count"], 2)
        self.assertAlmostEqual(result["mean_nll"], math.log(6)/2)
        with self.assertRaises(ValueError):
            packed_targets([1, 0, 2], eos_id=2, pad_id=2, vocab_size=3)

    def test_deny_bad_masks_lengths_tokens_and_logits(self):
        for edit in (dict(response=[[False]*4]*2), dict(response=[[False, True, True, True], [False]*4]),
                     dict(response=[[True]*3+[False], [False]*4]),
                     dict(response=[[False, 1, True, False], [False]*4]),
                     dict(lengths=[4, 2]), dict(lengths=[3]), dict(tokens=[[1, 0, 2, 0], [1, 2, 2, 2]]),
                     dict(logits=[[[0, 0, math.nan]]*4]*2)):
            with self.assertRaises(ValueError):
                response_loss(**dict(self.batch, **edit))

    def test_mutations_fail_even_with_same_scalar(self):
        ref = response_loss(**self.batch)
        for edit in (dict(count=3), dict(mean_nll=0), dict(targets=[[2, None, None, None], [None]*4]),
                     dict(contributions=ref["contributions"][::-1])):
            with self.assertRaises(ValueError):
                compare(dict(ref, **edit), ref)
