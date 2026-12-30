"""Numerical selection and cache protocol checks using scripted reference logits."""

import math
import random
import unittest

from model_architectures.generation import generate


def row(scores):
    logits = [-1000.0] * 65536
    for token, score in scores.items():
        logits[token] = score
    return tuple(logits)


class Script:
    def __init__(self, *rows):
        self.rows = rows
        self.calls = []

    def decoder(self):
        calls = []
        self.calls.append(calls)
        rows = iter(self.rows)

        class Decoder:
            def extend(self, tokens):
                calls.append(tuple(tokens))
                return next(rows)

        return Decoder()


class GenerationTest(unittest.TestCase):
    def test_prefill_once_incremental_then_stop_without_extra_append(self):
        model = Script(row({518: 1}), row({3: 1}))
        result = generate(model, [6, 65], max_new_tokens=3, cache_tokens=5, stop_ids=[3])
        self.assertEqual(result["token_ids"], [518, 3])
        self.assertEqual(result["finish_reason"], "stop_id")
        self.assertEqual((result["prompt_tokens"], result["generated_tokens"], result["cached_tokens"]), (2, 2, 3))
        self.assertEqual(model.calls, [[(6, 65), (518,)]])
        again = generate(model, [6], max_new_tokens=1, cache_tokens=2)
        self.assertEqual(again["finish_reason"], "length")
        self.assertEqual(again["cached_tokens"], 1)
        self.assertEqual(model.calls[-1], [(6,)])

    def test_greedy_ties_and_policy_intersection(self):
        seen = []

        def restrict(prefix):
            seen.append(prefix)
            return (3, 5, 6, 9) if len(prefix) == 1 else [6]

        logits = row({3: 11, 5: 1, 6: 1, 9: 15})
        result = generate(Script(logits, logits), [1], max_new_tokens=2, token_policy=restrict,
                          allowed_ids=[3, 6, 5], blocked_ids=[3])
        self.assertEqual(result["token_ids"], [5, 6])
        self.assertEqual(seen, [(1,), (1, 5)])

    def test_stop_sequence_uses_generated_tokens_only(self):
        model = Script(row({65: 1}), row({66: 1}), row({65: 1}))
        result = generate(model, [66], max_new_tokens=5, stop_sequences=[[66, 65]])
        self.assertEqual(result["token_ids"], [65, 66, 65])
        self.assertEqual(result["finish_reason"], "stop_sequence")
        self.assertEqual(model.calls, [[(66,), (65,), (66,)]])

    def test_stop_callback_and_precedence(self):
        logits = row({42: 1})
        result = generate(Script(logits), [1], max_new_tokens=2, stop_policy=lambda tokens: tokens == (42,))
        self.assertEqual(result["finish_reason"], "stop_policy")
        also = generate(Script(logits), [1], max_new_tokens=1, stop_ids=(42,), stop_sequences=[[42]],
                        stop_policy=lambda _: self.fail("unexpected callback"))
        self.assertEqual(also["finish_reason"], "stop_id")
        with self.assertRaises(ValueError):
            generate(Script(logits), [1], max_new_tokens=1, stop_policy=lambda _: 1)

    def test_sampling_matches_known_cumulative_masses(self):
        # With seed 2 the draw is about 0.956. Top-p keeps either the
        # leading mass 4, masses 4 and 2, or all three masses 4, 2 and 1.
        logits = row({7: math.log(4), 8: math.log(2), 9: 0})
        for k, p, expected in ((None, 0.55, 7), (None, 0.8, 8), (None, 1, 9), (2, 1, 8), (1, 1, 7)):
            result = generate(Script(logits), [6], max_new_tokens=1, allowed_ids={9, 8, 7},
                              temperature=1, seed=2, top_k=k, top_p=p)
            self.assertEqual(result["token_ids"], [expected])
        cold = generate(Script(logits), [6], max_new_tokens=1, temperature=1e-8, seed=2)
        self.assertEqual(cold["token_ids"], [7])

    def test_seed_and_no_module_rng_mutation(self):
        state = random.getstate()
        logits = row({7: 10000, 8: 10000})
        model = Script(logits, logits, logits)
        draws = [generate(model, [6], max_new_tokens=3, temperature=0.7, top_k=2, seed=s)["token_ids"]
                 for s in (1, 1, 2)]
        self.assertEqual(draws, [[7, 8, 8], [7, 8, 8], [8, 8, 7]])
        self.assertEqual(random.getstate(), state)

    def test_budget_and_policy_errors_precede_decoder_use(self):
        model = Script()
        for override in ({"max_new_tokens": 0}, {"max_new_tokens": True}, {"cache_tokens": 1},
                         {"cache_tokens": 2049}, {"top_k": 0}, {"top_p": float("nan")},
                         {"temperature": -1}, {"temperature": math.inf}, {"seed": -2},
                         {"blocked_ids": [65536]}, {"stop_ids": [False]}, {"stop_sequences": [[]]},
                         {"allowed_ids": [1], "blocked_ids": [1]}, {"token_policy": lambda _: []},
                         {"stop_policy": "always"}):
            with self.assertRaises(ValueError):
                generate(model, [6], **dict({"max_new_tokens": 1}, **override))
        for prompt in ([], [0] * 2048, [True], [-1], [65536]):
            with self.assertRaises(ValueError):
                generate(model, prompt, max_new_tokens=1)
        self.assertEqual(model.calls, [])

    def test_invalid_second_step_does_not_reuse_cache(self):
        logits = row({7: 1})
        model = Script(logits)
        with self.assertRaises(ValueError):
            generate(model, [6], max_new_tokens=2, token_policy=lambda prefix: [7] if len(prefix) == 1 else [])
        self.assertEqual(model.calls, [[(6,)]])
        self.assertEqual(generate(model, [6], max_new_tokens=1)["token_ids"], [7])
        self.assertEqual(model.calls, [[(6,)], [(6,)]])

    def test_malformed_logits_even_for_blocked_tokens_fail(self):
        for bad in ([1], row({0: math.nan}), row({0: math.inf}), row({0: True})):
            with self.assertRaises(ValueError):
                generate(Script(bad), [6], max_new_tokens=1, blocked_ids=(0,))


if __name__ == "__main__":
    unittest.main()
