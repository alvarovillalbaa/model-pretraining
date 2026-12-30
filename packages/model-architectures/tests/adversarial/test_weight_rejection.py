"""T2 authored malformed weight artifacts and parameter-bound cache controls."""

from dataclasses import replace
import hashlib
import json
import unittest

from model_architectures import cached_forward, load_model, make_parameters, serialize_model


class WeightRejectionTests(unittest.TestCase):
    def setUp(self):
        self.p = make_parameters(4, 4, seed=7)
        self.tokenizer = {"revision": "authored/v1", "sha256": "a"*64}
        self.raw = serialize_model(self.p, self.tokenizer)

    def test_hash_tokenizer_shape_family_and_unknown_fields_reject(self):
        with self.assertRaises(ValueError): load_model(self.raw, expected_sha256="0"*64, expected_tokenizer=self.tokenizer)
        with self.assertRaises(ValueError): load_model(self.raw, expected_sha256=hashlib.sha256(self.raw).hexdigest(), expected_tokenizer=dict(self.tokenizer, revision="other"))
        for field, value in (("schema", "other/v1"), ("parameters", [1.0]), ("extra", 3)):
            data = json.loads(self.raw); data[field] = value; raw = json.dumps(data).encode()
            with self.assertRaises(ValueError): load_model(raw, expected_sha256=hashlib.sha256(raw).hexdigest(), expected_tokenizer=self.tokenizer)
        data = json.loads(self.raw); data["config"]["layers"] = True; raw = json.dumps(data).encode()
        with self.assertRaises(ValueError): load_model(raw, expected_sha256=hashlib.sha256(raw).hexdigest(), expected_tokenizer=self.tokenizer)

    def test_nonfinite_weights_and_cross_model_cache_are_rejected(self):
        bad = replace(self.p, values=(float("nan"),)+self.p.values[1:])
        with self.assertRaises(ValueError): serialize_model(bad, self.tokenizer)
        _, cache = cached_forward([1], self.p)
        with self.assertRaises(ValueError): cached_forward([1], make_parameters(4, 4, seed=8), cache)


if __name__ == "__main__": unittest.main()
