"""T2 numerical hand references, finite differences and portable model examples."""

from dataclasses import replace
from decimal import Decimal, localcontext
import hashlib
import math
import unittest

from model_architectures import (cached_forward, evaluate, forward, generate,
                                 load_model, make_parameters, parameter_sections,
                                 serialize_model)


TOKENIZER = {"revision": "authored/v1", "sha256": "a" * 64}


class AttentionTests(unittest.TestCase):
    def test_zero_weight_hand_loss_and_bias_gradient(self):
        p = make_parameters(3, 3, dimension=2); p = replace(p, values=(0.0,)*len(p.values))
        result = evaluate([1, 2], [0, 1], [[True, False], [True, True]], [2, -100], p)
        self.assertAlmostEqual(result.loss_sum, math.log(3), places=15)
        bias = parameter_sections(p)[-1]
        self.assertEqual(result.gradient[:bias.start], (0.0,)*bias.start)
        for actual, expected in zip(result.gradient[bias.start:], (1/3, 1/3, -2/3)):
            self.assertAlmostEqual(actual, expected, places=15)

    def test_confident_winner_keeps_positive_loss_and_balanced_bias_gradient(self):
        p = make_parameters(2, 1, dimension=1)
        bias = parameter_sections(p)[-1]
        for gap, offset in ((40, 0), (40, 128), (700, 0)):
            with self.subTest(gap=gap, offset=offset):
                params = replace(p, values=(0.0,) * bias.start + (float(offset), float(offset - gap)))
                row = ([0], [0], [[True]], [0], params)
                current = evaluate(*row)
                with localcontext() as context:
                    context.prec = 360
                    tail = Decimal(-gap).exp()
                    expected_loss = float((1 + tail).ln())
                    expected_gradient = float(tail / (1 + tail))
                self.assertTrue(math.isclose(current.loss_sum, expected_loss, rel_tol=1e-15))
                self.assertEqual(evaluate(*row, gradient=False).loss_sum, current.loss_sum)
                chosen, other = current.gradient[bias.start:]
                self.assertTrue(math.isclose(other, expected_gradient, rel_tol=1e-15))
                self.assertEqual(chosen, -other)

    def test_shifted_loss_keeps_the_full_gap_for_a_low_probability_target(self):
        p = make_parameters(2, 1, dimension=1)
        bias = parameter_sections(p)[-1]
        p = replace(p, values=(0.0,) * bias.start + (1000.0, 960.0))
        result = evaluate([0], [0], [[True]], [1], p)
        self.assertEqual(result.loss_sum, 40.0)
        self.assertEqual(result.gradient[bias.start:], (1.0, -1.0))

    def test_saturated_attention_preserves_query_and_key_derivatives(self):
        params = make_parameters(2, 2, dimension=1)
        sections = {section.name: section.start for section in parameter_sections(params)}
        mask = [[True, False], [True, True]]
        for gap in (40, 700):
            with self.subTest(gap=gap):
                values = [0.0] * len(params.values)
                values[sections["token_embedding"] + 1] = 1.0
                for name, value in (("layer0.q", gap), ("layer0.k", 1), ("layer0.v", 1),
                                    ("layer0.o", 1), ("head", 1)):
                    values[sections[name]] = float(value)
                result = evaluate([0, 1], [0, 1], mask, [-100, 1], replace(params, values=tuple(values)))
                with localcontext() as context:
                    context.prec = 360
                    tail = Decimal(-gap).exp()
                    winner = 1 / (1 + tail)
                    exp = (2 * (1 + winner)).exp()
                    first = (exp - 1) / (exp + 1)
                    exp = (2 * first).exp()
                    logit = (exp - 1) / (exp + 1)
                    probability = 1 / (1 + (-logit).exp())
                    query = probability * (1 - logit**2) * (1 - first**2) * tail * winner**2
                self.assertTrue(math.isclose(result.gradient[sections["layer0.q"]], float(query), rel_tol=2e-14))
                self.assertTrue(math.isclose(result.gradient[sections["layer0.k"]], float(gap * query), rel_tol=2e-14))

    def test_all_parameter_derivatives_match_scalar_differences(self):
        p = make_parameters(4, 3, dimension=2, seed=29)
        inputs = ([0, 1, 2], [0, 1, 2], [[True, False, False], [True, True, False], [True]*3], [1, 3, 2])
        analytical = evaluate(*inputs, p)
        for index, gradient in enumerate(analytical.gradient):
            high, low = list(p.values), list(p.values); high[index] += 1e-5; low[index] -= 1e-5
            numeric = (evaluate(*inputs, replace(p, values=tuple(high)), gradient=False).loss_sum
                       - evaluate(*inputs, replace(p, values=tuple(low)), gradient=False).loss_sum) / 2e-5
            self.assertLess(abs(gradient-numeric), 2e-8 + 1e-5*abs(numeric))

    def test_future_tokens_do_not_change_earlier_logits(self):
        p = make_parameters(5, 5, seed=17)
        self.assertEqual(forward([0, 1, 2], p).logits[:2], forward([0, 1, 4], p).logits[:2])

    def test_cache_and_full_causal_computation_match_at_every_append(self):
        p = make_parameters(5, 6, seed=3); cache = None; tokens = [1, 2, 3, 4]
        for index, token in enumerate(tokens):
            logits, cache = cached_forward([token], p, cache)
            self.assertEqual(logits[-1], forward(tokens[:index+1], p).logits[-1])
        changed = replace(p, values=(p.values[0]+0.1,) + p.values[1:])
        with self.assertRaises(ValueError): cached_forward([1], changed, cache)

    def test_weight_roundtrip_keeps_forward_and_generation_exact(self):
        p = make_parameters(8, 8, seed=11); raw = serialize_model(p, TOKENIZER)
        loaded = load_model(raw, expected_sha256=hashlib.sha256(raw).hexdigest(), expected_tokenizer=TOKENIZER)
        self.assertEqual(p, loaded.parameters)
        self.assertEqual(forward([1, 2, 3], p), forward([1, 2, 3], loaded.parameters))
        self.assertEqual(generate([1, 2], p, max_new_tokens=3), generate([1, 2], loaded.parameters, max_new_tokens=3))

    def test_generation_ties_eos_and_context_bounds(self):
        p = make_parameters(3, 4); p = replace(p, values=(0.0,)*len(p.values))
        self.assertEqual(generate([1], p, max_new_tokens=3), (0, 0, 0))
        self.assertEqual(generate([1], p, max_new_tokens=3, eos_id=0), (0,))
        with self.assertRaises(ValueError): generate([1, 2], p, max_new_tokens=3)
        with self.assertRaises(ValueError): forward([True], p)


if __name__ == "__main__": unittest.main()
