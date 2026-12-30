"""Independent causal math, cache isolation and incremental generation."""

from dataclasses import replace
from itertools import permutations
import math
import struct
import unittest
from unittest.mock import patch

from model_architectures import (KVDecoder, forward, generate, generate_batch, iter_generate,
                                 make_parameters, parameter_sections)
from model_architectures import attention


def fixture_model(parts, *, dimension=1):
    params = make_parameters(3, 4, dimension=dimension)
    values = [0.0] * len(params.values)
    for section in parameter_sections(params):
        if section.name in parts:
            values[section.start:section.start + section.size] = parts[section.name]
    return replace(params, values=tuple(values))


class IncrementalTests(unittest.TestCase):
    def test_hand_computed_layer_specific_values_and_absolute_positions(self):
        params = fixture_model({
            "token_embedding": [0, 0.2, 0.8], "position_embedding": [0, 0.1, 0.2, 0.3],
            "layer0.v": [1], "layer0.o": [1], "layer1.v": [1], "layer1.o": [1],
            "head": [1, -1, 0], "bias": [0.1, 0.5, 0],
        })
        decoder = KVDecoder(params)
        first_layer = [math.tanh(0.4), math.tanh(0.9 + (0.2 + 0.9) / 2)]
        first = math.tanh(2 * first_layer[0])
        second = math.tanh(first_layer[1] + sum(first_layer) / 2)
        for token, hidden in [(1, first), (2, second)]:
            for actual, expected in zip(decoder.append(token), (hidden + 0.1, 0.5 - hidden, 0)):
                self.assertAlmostEqual(actual, expected, places=15)
        self.assertEqual(decoder.length, 2)
        self.assertNotEqual(KVDecoder(params).append(2), forward([1, 2], params).logits[-1])

    def test_every_logit_matches_full_forward_even_at_context_and_vocabulary_bounds(self):
        for size, context, width, seed in [(2, 1, 1, 3), (7, 17, 3, 19), (327, 128, 1, 43),
                                            (327, 16, 16, 457)]:
            with self.subTest(size=size, context=context, width=width):
                params = make_parameters(size, context, width, seed)
                prompt = [(i * i + seed) % size for i in range(context - 1)] + [size - 1]
                decoder = KVDecoder(params)
                expected = forward(prompt, params).logits
                for token, row in zip(prompt, expected):
                    self.assertEqual(struct.pack(f"{size}d", *decoder.append(token)),
                                     struct.pack(f"{size}d", *row))
                self.assertEqual(decoder.length, context)
                with self.assertRaises(ValueError):
                    decoder.append(0)
                self.assertEqual(decoder.length, context)

    def test_interleaved_sequences_and_other_weights_have_independent_state(self):
        a = make_parameters(8, 4, seed=7)
        b = make_parameters(8, 4, seed=399)
        original, other_prompt, other_model = KVDecoder(a), KVDecoder(a), KVDecoder(b)
        self.assertEqual(original.append(0), forward([0], a).logits[0])
        self.assertEqual(other_prompt.append(1), forward([1], a).logits[0])
        self.assertEqual(other_model.append(0), forward([0], b).logits[0])
        self.assertEqual(original.append(2), forward([0, 2], a).logits[1])
        self.assertEqual(other_prompt.append(2), forward([1, 2], a).logits[1])
        self.assertEqual(other_model.append(2), forward([0, 2], b).logits[1])

    def test_invalid_token_or_nonfinite_later_layer_leaves_cache_at_same_position(self):
        params = fixture_model({
            "token_embedding": [0, 10, 0], "layer1.v": [4], "layer1.o": [1.7e308],
            "head": [1, 0, -1],
        })
        decoder = KVDecoder(params)
        decoder.append(0)
        for invalid in (True, 3, -1, 1):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                decoder.append(invalid)
            self.assertEqual(decoder.length, 1)
        self.assertEqual(decoder.append(2), forward([0, 2], params).logits[-1])

    def test_overflowing_products_cancel_and_preserve_a_finite_score_difference(self):
        large = 2.0**520
        params = fixture_model({
            "token_embedding": [1, 1, 0, 1, 0, 0, 1, 0, 0],
            "layer0.q": [large, large, 1, 0, 0, 0, 0, 0, 0],
            "layer0.k": [large, -large, 0, 0, 0, 1, 0, 0, 0],
            "layer0.v": [0, 0, 0, 1, 0, 0, 0, 0, 0],
            "layer0.o": [1, 0, 0, 0, 0, 0, 0, 0, 0],
            "head": [1, 0, 0, 0, 0, 0, 0, 0, 0],
            "bias": [0, 0.72, 0],
        }, dimension=3)
        tokens = (0, 1)
        weight = 1 / (1 + math.exp(-1 / math.sqrt(3)))
        rows = forward(tokens, params).logits
        self.assertAlmostEqual(rows[-1][0], math.tanh(math.tanh(1 + weight)), places=15)
        decoder = KVDecoder(params)
        self.assertEqual(tuple(decoder.append(token) for token in tokens), rows)
        self.assertEqual(generate(tokens, params, max_new_tokens=2), (0, 0))
        self.assertEqual(tuple(iter_generate(tokens, params, max_new_tokens=2)), (0, 0))
        self.assertEqual(generate_batch((tokens, (0, 2)), params, max_new_tokens=(2, 1)),
                         ((0, 0), (0,)))

    def test_value_projection_recovers_finite_residue_from_products_or_sum_overflow(self):
        for name, coordinates, coefficients in (
            ("products", [2.0**520, 2.0**520, 1], [2.0**520, -2.0**520, 1]),
            ("sum", [2.0**512] * 4 + [1], [2.0**511] * 2 + [-2.0**511] * 2 + [1]),
        ):
            with self.subTest(overflow=name):
                width = len(coordinates)
                value_weights = [0] * (width * width)
                value_weights[::width] = coefficients
                output_weights = [0] * (width * width)
                output_weights[width - 1] = 1
                params = fixture_model({
                    "token_embedding": [0] * width + coordinates + [0] * width,
                    "layer0.v": value_weights, "layer0.o": output_weights,
                    "head": [0] * (3 * (width - 1)) + [1, 0, 0],
                }, dimension=width)
                tokens = (0, 1, 2)
                # The exact V projections are 0, 1, 0. Q and K are zero,
                # so the value contribution at each position is the prefix mean.
                expected = tuple((math.tanh(math.tanh(value)), 0, 0)
                                 for value in (0, 1 + 1 / 2, 1 / 3))
                self.assertEqual(forward(tokens, params).logits, expected)
                decoder = KVDecoder(params)
                self.assertEqual(tuple(decoder.append(token) for token in tokens), expected)

    def test_unrepresentable_value_projection_leaves_cache_at_same_position(self):
        large = 2.0**520
        params = fixture_model({
            "token_embedding": [0, 0, large, 0, 1, 0],
            "layer0.v": [large, 0, 0, 0],
        }, dimension=2)
        decoder = KVDecoder(params)
        decoder.append(0)
        with self.assertRaisesRegex(ValueError, "nonfinite numeric intermediate"):
            forward((0, 1), params)
        with self.assertRaisesRegex(ValueError, "nonfinite numeric intermediate"):
            decoder.append(1)
        self.assertEqual(decoder.length, 1)
        self.assertEqual(decoder.append(2), forward((0, 2), params).logits[-1])

    def test_scaling_rescues_unscaled_sum_but_unrepresentable_score_leaves_cache_intact(self):
        magnitude = 6 * 2.0**509
        query = (magnitude, magnitude)
        scale = 1 / math.sqrt(2)
        # Both products are finite. Their sum becomes representable after scaling.
        self.assertEqual(attention._attention_weights(query, (query, (0.0, 0.0)), scale), [1.0, 0.0])
        self.assertEqual(attention._scaled_attention_score(query, query, scale), math.ldexp(72 * scale, 1018))

        large = 2.0**520
        params = fixture_model({
            "token_embedding": [0, 0, 1, 0, 0, 0],
            "layer0.q": [large, large, 0, 0],
            "layer0.k": [large, large, 0, 0],
        }, dimension=2)
        decoder = KVDecoder(params)
        decoder.append(0)
        with self.assertRaisesRegex(ValueError, "nonfinite attention score"):
            forward((0, 1), params)
        with self.assertRaisesRegex(ValueError, "nonfinite attention score"):
            decoder.append(1)
        self.assertEqual(decoder.length, 1)
        self.assertEqual(decoder.append(2), forward((0, 2), params).logits[-1])

    def test_generation_matches_reference_with_ties_eos_and_request_bounds(self):
        params = make_parameters(7, 8, seed=19)
        zeros = replace(params, values=(0.0,) * len(params.values))
        for model, eos in ((params, None), (params, 4), (zeros, None), (zeros, 0)):
            with self.subTest(eos=eos):
                options = {"max_new_tokens": 6, "eos_id": eos}
                self.assertEqual(tuple(iter_generate([1, 2], model, **options)),
                                 generate([1, 2], model, **options))
        self.assertEqual(tuple(iter_generate([1], zeros, max_new_tokens=3, eos_id=0)), (0,))
        self.assertEqual(tuple(iter_generate([1], zeros, max_new_tokens=0)), ())
        for prompt, options in [([], {"max_new_tokens": 1}), ([False], {"max_new_tokens": 0}),
                                ([1], {"max_new_tokens": 8}), ([1], {"max_new_tokens": True}),
                                ([1], {"max_new_tokens": 1, "eos_id": True})]:
            with self.subTest(prompt=prompt, options=options), self.assertRaises(ValueError):
                tuple(iter_generate(prompt, zeros, **options))

    def test_generator_stays_lazy_and_does_not_reprocess_the_prefix(self):
        p = make_parameters(3, 8, seed=0)
        p = replace(p, values=(0.0,) * len(p.values))
        with patch.object(KVDecoder, "append", autospec=True, side_effect=KVDecoder.append) as append:
            generation = iter_generate((2, 1, 2), p, max_new_tokens=3)
            self.assertEqual(append.call_count, 0)
            self.assertEqual(next(generation), 0)
            self.assertEqual([call.args[1] for call in append.call_args_list], [2, 1, 2])
            self.assertEqual(list(generation), [0, 0])
            self.assertEqual([call.args[1] for call in append.call_args_list], [2, 1, 2, 0, 0])

    def test_batch_matches_independent_forward_for_ragged_prefixes_and_any_order(self):
        scenarios = [
            (((1, 2), (1, 2, 3), (1, 2, 4)), (2, 0, 4)),
            (((1,), (2, 2), (3, 4)), (1, 4, 2)),
            (((1, 2), (1, 2), (1, 2)), (1, 3, 0)),
            (((1, 2, 3, 4, 5, 6, 0),), (1,)),
        ]
        for seed in (5, 13):
            params = make_parameters(7, 8, dimension=3, seed=seed)
            for prompts, budgets in scenarios:
                for eos in (None, 0, 3):
                    expected = tuple(generate(prompt, params, max_new_tokens=budget, eos_id=eos)
                                     for prompt, budget in zip(prompts, budgets))
                    for order in permutations(range(len(prompts))):
                        with self.subTest(seed=seed, prompts=prompts, eos=eos, order=order):
                            self.assertEqual(generate_batch([prompts[i] for i in order], params,
                                                            max_new_tokens=[budgets[i] for i in order], eos_id=eos),
                                             tuple(expected[i] for i in order))

    def test_batch_executes_the_common_prefix_once_and_can_stop_all_lanes_on_eos(self):
        base = make_parameters(7, 8, dimension=1)
        params = replace(base, values=(0.0,) * len(base.values))
        prompts, budgets = ((3, 4, 1), (3, 4), (3, 4, 2, 1)), (3, 1, 2)
        calls = []
        original = attention._attention_weights

        def record(query, keys, scale):
            calls.append(len(keys))
            return original(query, keys, scale)

        with patch.object(attention, "_attention_weights", record):
            self.assertEqual(generate_batch(prompts, params, max_new_tokens=budgets, eos_id=0), ((0,), (0,), (0,)))
        # Prefix length two costs 6 scores across both layers, saved twice.
        self.assertEqual(sum(calls), sum(len(prompt) * (len(prompt) + 1) for prompt in prompts) - 2 * 6)

    def test_malformed_late_lane_is_rejected_before_prefill(self):
        p = make_parameters(7, 8)
        cases = [((), (), None), ([(1,)] * 9, [1] * 9, None), ([(1,)], [], None),
                 ([(1,), (1, False)], [1, 1], None), ([(1,), (1, 7)], [1, 1], None),
                 ([(1,), ()], [1, 0], None), ([(1,), (1, 2)], [1, 7], None),
                 ([(1,), (1,)], [1, True], 0), ([(1,)], [1], False)]
        for prompts, budgets, eos in cases:
            with self.subTest(prompts=prompts, budgets=budgets, eos=eos), patch.object(KVDecoder, "append") as append:
                with self.assertRaises(ValueError):
                    generate_batch(prompts, p, max_new_tokens=budgets, eos_id=eos)
                append.assert_not_called()
