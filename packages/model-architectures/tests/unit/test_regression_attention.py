from decimal import Decimal, localcontext
from hashlib import sha256
import math
import unittest

from model_architectures.regression_attention import (
    RegressionConfig, dump_weights, evaluate, load_weights, make_weights,
)


class RegressionAttentionTests(unittest.TestCase):
    def test_one_layer_linear_and_softmax_hand_predictions(self):
        # Row-major W leaves only the x*x' term. Value equals the support label.
        weights = (1, 0, 0, 0, 0, 0, 1)
        for mode, expected in (("linear", 4), ("softmax", 2 * math.tanh(2))):
            config = RegressionConfig(1, depth=1, attention=mode)
            output = evaluate(config, weights, [[-1], [1]], [-2, 2], [2])
            self.assertAlmostEqual(output.prediction, expected)
            self.assertIsNone(output.loss)
            self.assertIsNone(output.gradient)

    def test_two_layers_change_the_demonstration_state_and_accumulate_query_updates(self):
        weights = (1, 0, 0, 0, 0, 0, 1) * 2
        result = evaluate(RegressionConfig(1), weights, [[-1], [1]], [-2, 2], [2], target=10, gradient=True)
        self.assertEqual(result.prediction, 12)
        self.assertEqual(result.loss, 2)
        self.assertEqual(len(result.gradient), len(weights))

    def test_query_target_can_only_change_the_loss_and_order_does_not_matter(self):
        rows, values, query = [[-0.5, 1.0], [1, 0.75], [0, -1]], [-2, 3, 4], [0.6, -0.5]
        for mode in ("linear", "softmax"):
            config = RegressionConfig(2, attention=mode)
            weights = make_weights(config, seed=4)
            left = evaluate(config, weights, rows, values, query, target=0)
            right = evaluate(config, weights, rows, values, query, target=3, gradient=True)
            reordered = evaluate(config, weights, rows[::-1], values[::-1], query)
            self.assertEqual(left.prediction, right.prediction)
            self.assertNotEqual(left.loss, right.loss)
            self.assertAlmostEqual(left.prediction, reordered.prediction, places=14)
            changed = evaluate(config, weights, rows, values[::-1], query)
            self.assertGreater(abs(changed.prediction - reordered.prediction), 1e-3)

    def test_all_coordinates_match_independent_scalar_loss_differences(self):
        rows, labels, query = [[0.2, -0.7], [0, 1.1], [0.9, 0.4]], [-0.6, 1.8, -0.15], [0.3, 0.8]
        for mode in ("linear", "softmax"):
            config = RegressionConfig(2, depth=2, attention=mode)
            weights = make_weights(config, seed=2)
            expected = evaluate(config, weights, rows, labels, query, target=1.1, gradient=True)
            step = 1e-6
            for i, actual in enumerate(expected.gradient):
                with self.subTest(mode=mode, coordinate=i):
                    left, right = list(weights), list(weights)
                    left[i] -= step
                    right[i] += step
                    low = evaluate(config, left, rows, labels, query, target=1.1).loss
                    high = evaluate(config, right, rows, labels, query, target=1.1).loss
                    self.assertAlmostEqual(actual, (high - low) / (2 * step), places=8)

    def test_stable_softmax_at_large_scores_and_nonfinite_intermediates_reject(self):
        config = RegressionConfig(1, depth=1, attention="softmax")
        weights = (1, 0, 0, 0, 0, 0, 1)
        self.assertEqual(evaluate(config, weights, [[-999], [999]], [-2, 3], [500]).prediction, 3)
        with self.assertRaises(ValueError):
            evaluate(config, weights, [[1e308]], [1], [1e308])

    def test_saturated_softmax_keeps_the_winning_score_derivative(self):
        config = RegressionConfig(1, depth=1, attention="softmax")
        for gap in (40, 700):
            with self.subTest(gap=gap):
                weights = (gap, 0, 0, 0, 0, 0, 1)
                result = evaluate(config, weights, [[0], [1]], [0, 1], [1], target=0, gradient=True)
                with localcontext() as context:
                    context.prec = 360
                    tail = Decimal(-gap).exp()
                    expected = float(tail / (1 + tail)**3)
                self.assertEqual(result.prediction, 1.0)
                self.assertTrue(math.isclose(result.gradient[0], expected, rel_tol=1e-15))
                self.assertEqual(result.gradient[1], 0.0)  # This term shifts both scores equally.

    def test_configuration_seed_shape_and_numeric_rejections(self):
        for definition in ({"features": True}, {"features": 5}, {"features": 1, "attention": "unknown"},
                           {"features": 1, "depth": 0}, {"features": 1, "max_context": 33}):
            with self.subTest(definition=definition), self.assertRaises(ValueError):
                RegressionConfig(**definition)
        config = RegressionConfig(1, max_context=1)
        weights = make_weights(config, 0)
        self.assertEqual(weights, make_weights(config, 0))
        self.assertNotEqual(weights, make_weights(config, 1))
        with self.assertRaises(ValueError):
            make_weights(config, True)
        for rows, labels, query in (([], [], [1]), ([[1], [2]], [1, 2], [3]),
                                    ([[1]], [], [2]), ([[1]], [2], [True]),
                                    ([[float("nan")]], [1], [1]), ([[1]], [1], [1, 2])):
            with self.assertRaises(ValueError):
                evaluate(config, weights, rows, labels, query)
        with self.assertRaises(ValueError):
            evaluate(config, weights, [[1]], [1], [1], gradient=True)
        with self.assertRaises(ValueError):
            evaluate(config, weights[:-1], [[1]], [1], [1])

    def test_portable_weights_bind_config_exact_bytes_and_shape(self):
        config = RegressionConfig(2, attention="softmax")
        weights = make_weights(config, 9)
        encoded = dump_weights(config, weights)
        self.assertEqual(load_weights(encoded, expected_sha256=sha256(encoded).hexdigest()), (config, weights))
        with self.assertRaisesRegex(ValueError, "digest"):
            load_weights(encoded + b" ", expected_sha256=sha256(encoded).hexdigest())
        for invalid in (encoded + b" ", encoded.replace(b'"depth":2', b'"depth":5'),
                        encoded.replace(b'"features":2', b'"features":2,"features":2'),
                        encoded.replace(b'"weights":[', b'"weights":[0,'),
                        encoded.replace(b'regression-attention/v1', b'regression-attention/v2')):
            with self.subTest(invalid=invalid[:78]), self.assertRaises(ValueError):
                load_weights(invalid, expected_sha256=sha256(invalid).hexdigest())
