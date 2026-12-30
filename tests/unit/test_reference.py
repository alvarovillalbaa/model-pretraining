import math
import unittest

from model_pretraining.reference import (
    compare_restart, evaluate_packed, packed_loss, packed_targets, training_memory, validate_recipe,
)


class ScheduleTest(unittest.TestCase):
    def setUp(self):
        # Reconstruct the frozen producer fixture from the architecture table,
        # independently of the model package and without allocating weights.
        self.model = dict(name="lab-300m", parameters=300459008, architecture="dense-gqa-rmsnorm-rope-swiglu",
                          initialization="random", vocab_size=65536, tied_embeddings=True, layers=20,
                          width=1024, query_heads=8, kv_heads=2, head_dim=128, ffn_width=2944)
        tensors = {"embedding": [65536, 1024], "final_norm": [1024]}
        for i in range(1, 21):
            shapes = {"q": [1024, 1024], "o": [1024, 1024], "v": [256, 1024], "k": [256, 1024],
                      "up": [2944, 1024], "gate": [2944, 1024], "down": [1024, 2944],
                      "attn_norm": [1024], "ffn_norm": [1024]}
            tensors.update({f"layer.{i}.{k}": s for k, s in shapes.items()})
        self.graph = dict(schema="model-architectures.family/v1", model=self.model, parameters=300459008,
                          active_proxy=300459008, tensors=tensors, tied={"readout": "embedding"})
        self.recipe = dict(stage="pretrain", model=self.model, experiment_id="lab-300m-pretrain-smoke-v001",
                           training=dict(tokens_target=1048576, global_batch_tokens=8192, sequence_length=512),
                           checkpointing=dict(interval_steps=64))

    def test_schedule_and_mutations(self):
        smoke = validate_recipe(self.recipe, self.graph)
        self.assertEqual(smoke["checkpoint_steps"], [64, 128])
        pilot = dict(self.recipe, experiment_id="lab-300m-pretrain-pilot-v001", checkpointing=dict(interval_steps=256),
                     training=dict(tokens_target=134217728, global_batch_tokens=65536, sequence_length=2048))
        self.assertEqual(validate_recipe(pilot, self.graph)["evaluation_steps"], list(range(128, 2049, 128)))
        for edit in ({"checkpointing": {"interval_steps": 1}}, {"model": dict(self.model, width=512)},
                     {"training": dict(self.recipe["training"], tokens_target=0)}):
            with self.assertRaises(ValueError):
                validate_recipe(dict(self.recipe, **edit), self.graph)
        self.graph["tensors"]["layer.1.v"].reverse()
        with self.assertRaises(ValueError):
            validate_recipe(self.recipe, self.graph)

    def test_restart_binds_every_state_component(self):
        names = ("model", "tokenizer", "data", "rng", "optimizer", "scheduler", "gradient_scaler",
                 "pending_gradients", "next_batch", "fixed_prompt_logits")
        state = {f"{name}_sha256": "a" * 64 for name in names}
        state.update(recipe_sha256=validate_recipe(self.recipe, self.graph)["recipe_sha256"],
                     update=64, token_cursor=524288, accumulation_position=0, loss=1.5)
        self.assertTrue(compare_restart(self.recipe, self.graph, state, dict(state))["equal"])
        for name in names:
            key = f"{name}_sha256"
            changed = dict(state, **{key: "b" * 64})
            evidence = compare_restart(self.recipe, self.graph, state, changed)
            self.assertFalse(evidence["equal"])
            self.assertEqual(evidence["differences"], [key])
        with self.assertRaises(ValueError):
            compare_restart(self.recipe, self.graph, state, dict(state, token_cursor=524289))


class PackedTest(unittest.TestCase):
    def test_reset_decoder_and_full_vocabulary_loss(self):
        prefixes = []

        class Decoder:
            def __init__(self):
                prefixes.append([])

            def extend(self, tokens):
                prefixes[-1].extend(tokens)
                return (0.0,) * 65536

        result = evaluate_packed([6, 65, 3, 6, 66, 3, 4], decoder_factory=Decoder, eos_id=3, pad_id=4)
        self.assertEqual(prefixes, [[6, 65], [6, 66]])
        self.assertEqual(result["count"], 4)
        self.assertAlmostEqual(result["mean_loss"], math.log(65536))

    def test_full_fp32_memory_floor(self):
        result = training_memory(available_bytes=4807344128, activation_bytes=1,
                                 temporary_bytes=2, checkpoint_buffer_bytes=3)
        self.assertEqual(result["headroom_bytes"], -6)
        self.assertFalse(result["estimated_fit"])

    def test_document_reset_and_eos(self):
        tokens = [0, 1, 3, 2, 3, 4]
        layout = packed_targets(tokens, eos_id=3, pad_id=4)
        self.assertEqual(layout["labels"], [1, 3, None, 3, None, None])
        self.assertEqual(layout["attention_starts"], [0, 0, 0, 3, 3, None])
        self.assertEqual(layout["positions"], [0, 1, 2, 0, 1, None])
        self.assertEqual(layout["non_padding_tokens"], 5)
        self.assertEqual(layout["eos_targets"], 2)

    def test_hand_loss_and_gradients(self):
        logits = [[1000] * 5, [0, 0, 0, math.log(4), 0], None, [-1000] * 5, None, None]
        gradients = {}
        observed = packed_loss([0, 1, 3, 2, 3, 4], logits, eos_id=3, pad_id=4,
                               vocab_size=5, gradient=gradients.__setitem__)
        self.assertEqual((observed["count"], observed["eos_targets"]), (3, 2))
        self.assertAlmostEqual(observed["loss_sum"], math.log(50))
        self.assertAlmostEqual(observed["mean_loss"], math.log(50) / 3)
        self.assertEqual(set(gradients), {0, 1, 3})
        self.assertAlmostEqual(gradients[1][3], -0.5)
        self.assertAlmostEqual(sum(gradients[0]), 0)

    def test_fail_closed(self):
        for tokens in ([0, 4, 1], [3, 0], [1, 3, 3], [True], [65536], []):
            with self.assertRaises(ValueError):
                packed_targets(tokens, eos_id=3, pad_id=4)
        for logits in ([[0] * 5], [[math.inf] * 5, None], [[0] * 5, None, None], [[], None]):
            with self.assertRaises(ValueError):
                packed_loss([1, 3], logits, eos_id=3, pad_id=4, vocab_size=5)
        with self.assertRaises(ValueError):
            packed_loss([0], [None], eos_id=3, pad_id=4)
        with self.assertRaises(ValueError):
            validate_recipe({}, {"parameters": 300459008})


if __name__ == "__main__":
    unittest.main()
