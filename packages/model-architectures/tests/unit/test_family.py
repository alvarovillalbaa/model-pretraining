import hashlib
import math
import unittest

from model_architectures.dense import DenseReference, _attention, _rms, _rope, _silu
from model_architectures.family import depth_route, manifest, validate_model


class FamilyTest(unittest.TestCase):
    def test_inventory(self):
        for name, total, proxy in [
            ("lab-300m", 300459008, 300459008), ("lab-1b", 1004619776, 1004619776),
            ("lab-3b", 2976107520, 1786948608), ("lab-7b", 6989189120, 2431029248),
            ("lab-32b", 32002418688, 6402766848),
        ]:
            inventory = manifest(name)
            self.assertEqual(validate_model(inventory["model"]), inventory)
            self.assertEqual((inventory["parameters"], inventory["active_proxy"]), (total, proxy))
            self.assertEqual(sum(math.prod(s) for s in inventory["tensors"].values()), total)
            self.assertNotIn("readout", inventory["tensors"])
            self.assertEqual(inventory["tied"], {"readout": "embedding"})
        self.assertEqual(manifest("lab-3b")["model"]["depth_layers"], list(range(3, 27)))
        self.assertEqual(manifest("lab-32b")["model"]["depth_layers"], list(range(11, 53)))
        self.assertEqual(manifest("lab-7b", top_k=2)["parameters"], 6989189120)
        self.assertGreater(manifest("lab-7b", top_k=2)["active_proxy"], 2431029248)

    def test_bad_recipes(self):
        model = manifest("lab-300m")["model"]
        for override in ({"layers": 20.0}, {"parameters": 300000000}, {"tied_embeddings": 1},
                         {"width": 512}, {"initialization": "parent"}, {"name": "other"},
                         {"top_k": 2}, {"extra_bias": True}):
            with self.assertRaises(ValueError):
                validate_model({**model, **override})

    def test_no_suffix_selection(self):
        scores = [-1.0, 0.1, 0.2]
        self.assertEqual(depth_route(scores, 0.1), (False, True, True))
        self.assertEqual(depth_route(scores + [90.0, 91.0], 0.1)[:3], depth_route(scores, 0.1))
        with self.assertRaises(ValueError):
            depth_route([0.0, math.nan], 0)

    def test_position_grouping_and_normalization(self):
        a = [0.0] * 256
        a[0], a[128] = 2, 3
        rotated = _rope(a, 1)
        self.assertAlmostEqual(rotated[0], 2 * math.cos(1))
        self.assertAlmostEqual(rotated[129], 3 * math.sin(1))
        self.assertAlmostEqual(math.hypot(*rotated), math.sqrt(13))
        history = [(a, [1.0] * 128 + [2.0] * 128)]
        prefix = _attention([0] * 1024, history)
        history.append((a, [3.0] * 128 + [6.0] * 128))
        self.assertEqual(prefix, [1.0] * 512 + [2.0] * 512)
        self.assertEqual(_attention([0] * 1024, history), [2.0] * 512 + [4.0] * 512)
        self.assertAlmostEqual(_rms([3, 4], (2, 1))[0], 6 / math.sqrt(12.50001))
        self.assertEqual(_silu(-1000), 0)

    def test_seeded_rows_and_restore(self):
        model = DenseReference(seed=23, tokenizer_sha256="a" * 64)
        raw = model.initialization()
        pin = hashlib.sha256(raw).hexdigest()
        restored = DenseReference.restore(raw, expected_sha256=pin, tokenizer_sha256="a" * 64)
        row = model.parameter_row("embedding", 65535)
        self.assertEqual(row, restored.parameter_row("embedding", 65535))
        self.assertNotEqual(row, model.parameter_row("embedding", 65534))
        self.assertNotEqual(row, DenseReference(seed=24, tokenizer_sha256="a" * 64).parameter_row("embedding", 65535))
        self.assertEqual(model.parameter_row("layer.20.ffn_norm"), (1.0,) * 1024)
        self.assertEqual(len(model.parameter_row("layer.20.down", 1023)), 2944)
        for damaged, checksum, tokenizer in [(raw, pin, "b" * 64), (raw + b" ", pin, "a" * 64)]:
            with self.assertRaises(ValueError):
                DenseReference.restore(damaged, expected_sha256=checksum, tokenizer_sha256=tokenizer)
        with self.assertRaises(ValueError):
            model.parameter_row("readout")
        for bad in ([], [65536], [True], [1] * 2049):
            with self.assertRaises(ValueError):
                model.forward(bad)


if __name__ == "__main__":
    unittest.main()
