"""Verify the tile format with an isolated layout fixture and no model allocation."""

from hashlib import sha256
from io import BytesIO
import json
import struct
import unittest
from unittest.mock import patch

import torch

from model_architectures import weight_tiles as wt
from model_architectures.family import manifest


PINS = {"tokenizer_sha256": "1" * 64, "checkpoint_sha256": "2" * 64}


def pin(raw):
    return sha256(raw).hexdigest()


class TileFormat(unittest.TestCase):
    def setUp(self):
        # A two-column matrix crosses the 256-row boundary. The vector
        # starts at a nonzero offset in a larger underlying tensor.
        self.matrix = torch.arange(257, dtype=torch.float32).view(-1, 1).expand(257, 2)
        self.norm = torch.tensor([4.0, -0.5, 1.0, 5.0])[1:3]
        self.weights = {"final_norm": self.norm, "embedding": self.matrix}
        self.layout = {"parameters": 516, "tensors": {"final_norm": [2], "embedding": [257, 2]}}
        self.mock = patch.object(wt, "manifest", return_value=self.layout)
        self.mock.start()
        self.addCleanup(self.mock.stop)
        self.sink = BytesIO()

    def export(self, *, sink=None, max_bytes=2064):
        return wt.export_weights(torch, self.weights, sink or self.sink, max_bytes=max_bytes, **PINS)

    def open(self, descriptor, read=None, **changes):
        args = dict(PINS, expected_sha256=pin(descriptor))
        args.update(changes)
        return wt.WeightTiles(torch, descriptor, read or (lambda i, n: self.sink.getvalue()[i:i+n]), **args)

    def test_roundtrip_exact_ranges_and_independent_storage(self):
        descriptor = self.export()
        self.assertEqual(self.sink.getvalue(), b"".join(struct.pack("<ff", i, i) for i in range(257))
                         + struct.pack("<ff", -0.5, 1.0))
        calls = []

        def read(offset, size):
            calls.append((offset, size))
            return self.sink.getvalue()[offset:offset+size]

        reader = self.open(descriptor, read)
        self.assertEqual(calls, [])
        self.assertTrue(reader.verify())
        self.assertEqual(calls, [(0, 2048), (2048, 8), (2056, 8)])
        self.assertEqual(reader.descriptor_sha256, pin(descriptor))
        self.assertEqual(reader.tokenizer_sha256, PINS["tokenizer_sha256"])
        self.assertEqual(reader.checkpoint_sha256, PINS["checkpoint_sha256"])
        tail = reader.tile("embedding", 256)
        self.assertEqual(tail.shape, (1, 2))
        self.assertEqual(tail.dtype, torch.float32)
        self.assertEqual(tail.device.type, "cpu")
        tail.zero_()
        self.assertTrue(torch.equal(reader.tile("embedding", 256), self.matrix[-1:]))
        self.assertTrue(torch.equal(reader.tile("final_norm", 0), self.norm))

    def test_header_identity_and_noncanonical_descriptor(self):
        raw = self.export()
        for key in ("expected_sha256", "tokenizer_sha256", "checkpoint_sha256"):
            with self.assertRaises(ValueError):
                self.open(raw, **{key: "9" * 64})
        for invalid in (raw + b"\n", b'{"model":"other",' + raw[1:], b'{"tiles":{}}'):
            with self.assertRaises(ValueError):
                self.open(invalid)
        for key, value in (("offset", False), ("first", 1), ("size", 8), ("shape", [128, 4]),
                           ("name", "readout"), ("sha256", None)):
            report = json.loads(raw)
            report["tiles"][0][key] = value
            with self.assertRaises(ValueError):
                self.open(wt._canonical(report))

    def test_failed_identity_before_any_write(self):
        with self.assertRaises(ValueError):
            self.export(max_bytes=2063)
        for bad in (torch.zeros(3), self.norm.double(), torch.empty(2, device="meta")):
            self.weights["final_norm"] = bad
            with self.assertRaises(ValueError):
                self.export()
        del self.weights["final_norm"]
        with self.assertRaises(ValueError):
            self.export()
        self.assertEqual(self.sink.tell(), 0)

    def test_partial_writes_and_nonfinite_data(self):
        class ShortWrite:
            def write(self, raw):
                return len(raw) - 1

        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.export(sink=ShortWrite())
        self.norm[0] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.export()

    def test_bad_address_short_range_and_content_corruption(self):
        raw = self.export()
        reader = self.open(raw)
        for address in (("readout", 0), ("embedding", 1), ("embedding", False), ("final_norm", 256)):
            with self.assertRaises(ValueError):
                reader.tile(*address)
        with self.assertRaisesRegex(ValueError, "range"):
            self.open(raw, lambda i, n: b"x" * (n - 1)).verify()
        self.sink.seek(2056)
        self.sink.write(b"x")
        with self.assertRaisesRegex(ValueError, "range"):
            reader.tile("final_norm")
        with self.assertRaisesRegex(ValueError, "range"):
            reader.verify()

    def test_nonfinite_bytes_rejected_even_with_matching_hash(self):
        report = json.loads(self.export())
        raw = struct.pack("<ff", float("inf"), 0.0)
        report["tiles"][-1]["sha256"] = pin(raw)
        reader = self.open(wt._canonical(report), lambda i, n: raw)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            reader.tile("final_norm")


class FullInventory(unittest.TestCase):
    def test_full_metadata_accounting_without_weights(self):
        shapes, report = wt._layout(**PINS)
        self.assertEqual(shapes, manifest("lab-300m")["tensors"])
        self.assertEqual(len(shapes), 182)
        self.assertEqual(len(report["tiles"]), 1057)
        self.assertEqual(report["payload_bytes"], 4 * 300459008)
        self.assertEqual(report["manifest_sha256"], "16cd159d5ef9215e58201a787f448450b87f7749eca696dc10669a906c020f91")
        self.assertEqual(max(t["size"] for t in report["tiles"]), 256 * 2944 * 4)


if __name__ == "__main__":
    unittest.main()
