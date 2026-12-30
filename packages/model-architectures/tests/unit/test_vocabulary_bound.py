"""T1 shape, highest-token and analytic-loss checks at the byte-BPE bound."""

from dataclasses import replace
from hashlib import sha256
import math
import unittest

from model_architectures import evaluate, load_model, make_parameters, parameter_sections, serialize_model


class VocabularyBoundTests(unittest.TestCase):
    def test_shape_and_analytic_gradient_at_maximum_vocabulary(self):
        vocabulary = 327
        parameters = make_parameters(vocabulary, 4, dimension=2, seed=11)
        self.assertEqual(len(parameters.values), 2 * vocabulary * 2 + 4 * 2 + 8 * 2**2 + vocabulary)
        sections = {section.name: section for section in parameter_sections(parameters)}
        self.assertEqual((sections["head"].rows, sections["head"].columns), (2, vocabulary))
        zeros = replace(parameters, values=(0.0,) * len(parameters.values))
        result = evaluate([326], [0], [[True]], [326], zeros)
        self.assertEqual(len(result.logits[0]), vocabulary)
        self.assertAlmostEqual(result.loss_sum, math.log(vocabulary))
        self.assertEqual(result.count, 1)
        bias = result.gradient[sections["bias"].start:]
        self.assertAlmostEqual(bias[0], 1 / vocabulary)
        self.assertAlmostEqual(bias[326], 1 / vocabulary - 1)
        self.assertAlmostEqual(math.fsum(bias), 0.0)

    def test_maximum_dimensions_roundtrip_under_portable_size_limit(self):
        parameters = make_parameters(327, 128, dimension=16, seed=22)
        tokenizer = {"revision": "authored/v1", "sha256": "a" * 64}
        raw = serialize_model(parameters, tokenizer)
        self.assertLess(len(raw), 1024 * 1024)
        restored = load_model(raw, expected_sha256=sha256(raw).hexdigest(), expected_tokenizer=tokenizer)
        self.assertEqual(restored.parameters, parameters)

    def test_out_of_range_inputs_remain_invalid(self):
        with self.assertRaisesRegex(ValueError, "vocab_size"):
            make_parameters(328, 4)
        parameters = make_parameters(327, 4)
        with self.assertRaisesRegex(ValueError, "token id"):
            evaluate([327], [0], [[True]], [326], parameters)
        with self.assertRaisesRegex(ValueError, "target"):
            evaluate([326], [0], [[True]], [327], parameters)
