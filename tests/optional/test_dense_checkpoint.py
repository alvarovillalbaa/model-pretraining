"""Tiny authored FP32 arrays only. No graph, optimizer or training data."""

from hashlib import sha256
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import torch

from model_pretraining.dense_checkpoint import checkpoint_writer, read_checkpoint
from model_pretraining.replay import digest


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name) / "fixture.bin"
        self.sampler = {"schema": "model-pretraining.dense-sampler-state/v1",
                        "update": 64, "identity_sha256": "a" * 64, "token_cursor": 524288,
                        "document_cursor": 1024, "next_batch_sha256": "b" * 64,
                        "next_documents_sha256": "c" * 64}
        self.record = {"schema": "model-pretraining.dense-boundary/v1", "update": 64,
                       "spec_sha256": "d" * 64, "sampler_sha256": digest(self.sampler),
                       "next_batch_sha256": self.sampler["next_batch_sha256"]}
        self.weights = {"w": torch.tensor([[2., 4.], [-1., -0.]]), "v": torch.tensor([3., 1.])}
        group = {"params": [0, 1], "betas": (0.9, 0.999), "lr": 0.01, "eps": 1e-8,
                 "weight_decay": 0., "amsgrad": False, "maximize": False, "foreach": False,
                 "capturable": False, "differentiable": False, "fused": None}
        self.moments = {"param_groups": [group], "state": {
            i: {"exp_avg": torch.full_like(w, -0.1), "exp_avg_sq": torch.full_like(w, 0.25),
                "step": torch.tensor(64.)} for i, w in enumerate(self.weights.values())}}

    def write(self, limit=4096):
        writer = checkpoint_writer(torch, self.path, sampler_state=self.sampler, max_bytes=limit)
        return writer(self.record, self.weights, self.moments)

    def read(self, pin, limit=4096):
        return read_checkpoint(torch, self.path, expected_sha256=pin, max_bytes=limit)

    def test_roundtrip_exact_fp32_independent_storage_and_deterministic_tiles(self):
        with patch("model_pretraining.dense_checkpoint._TILE", 2):
            pin = self.write()
            data = self.path.read_bytes()
            self.assertEqual(pin, sha256(data).hexdigest())
            loaded = self.read(pin, len(data))
        self.assertEqual(loaded.record, self.record)
        self.assertEqual(loaded.sampler_state, self.sampler)
        self.assertEqual(loaded.moments["param_groups"], self.moments["param_groups"])
        self.assertEqual(list(loaded.weights), list(self.weights))
        for i, (name, tensor) in enumerate(self.weights.items()):
            self.assertTrue(torch.equal(loaded.weights[name].view(torch.int32), tensor.view(torch.int32)))
            for key, moment in self.moments["state"][i].items():
                self.assertTrue(torch.equal(loaded.moments["state"][i][key], moment))
        self.path = self.path.with_name("second.bin")
        self.assertEqual(self.write(len(data)), pin)
        self.weights["w"].zero_()
        self.moments["state"][0]["exp_avg"].zero_()
        self.assertEqual(loaded.weights["w"][0, 0].item(), 2.)
        self.assertLess(loaded.moments["state"][0]["exp_avg"][0, 0].item(), 0.)
        loaded.weights["w"].zero_()
        self.assertEqual(self.read(pin).weights["w"][0, 0].item(), 2.)

    def test_exclusive_publish_and_byte_budget(self):
        with self.assertRaisesRegex(ValueError, "byte limit"):
            self.write(128)
        self.assertFalse(self.path.exists())
        pin = self.write()
        with self.assertRaises(FileExistsError):
            self.write()
        data = self.path.read_bytes()
        self.assertEqual(sha256(data).hexdigest(), pin)
        with self.assertRaisesRegex(ValueError, "byte limit"):
            self.read(pin, len(data) - 1)
        with self.assertRaises(ValueError):
            self.read(pin, True)

    def test_stale_sampler_order_or_cursor(self):
        for field, value in (("next_batch_sha256", "0" * 64), ("sampler_sha256", "0" * 64),
                             ("update", 128), ("update", True)):
            before = self.record[field]
            self.record[field] = value
            with self.assertRaises(ValueError):
                self.write()
            self.record[field] = before
        self.sampler["token_cursor"] -= 1
        self.record["sampler_sha256"] = digest(self.sampler)
        with self.assertRaisesRegex(ValueError, "cursor"):
            self.write()
        self.assertFalse(self.path.exists())

    def test_incomplete_or_invalid_optimizer_state_cleans_partial_file(self):
        state = self.moments["state"][1]
        for key, value in (("step", torch.tensor(63.)), ("step", torch.tensor([64.])),
                           ("exp_avg", torch.ones(3)), ("exp_avg", torch.zeros(2).double()),
                           ("exp_avg_sq", torch.tensor([0., -1.])), ("exp_avg", torch.tensor([1., float("nan")]))):
            before = state[key]
            state[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.write()
            self.assertEqual(list(self.path.parent.iterdir()), [])
            state[key] = before
        self.moments["param_groups"][0]["params"] = [1, 0]
        with self.assertRaisesRegex(ValueError, "AdamW"):
            self.write()
        self.moments["state"].pop(0)
        with self.assertRaisesRegex(ValueError, "inventories"):
            self.write()

    def test_terminal_marker_and_pilot_cadence(self):
        for update, budget, width, terminal in ((128, 8192, 512, True), (256, 65536, 2048, False),
                                                 (2048, 65536, 2048, True)):
            self.path = self.path.with_name(f"boundary-{update}.bin")
            self.sampler.update(update=update, token_cursor=budget * update,
                                document_cursor=budget * update // width)
            self.record["update"] = update
            for state in self.moments["state"].values():
                state["step"] = torch.tensor(float(update))
            for exhausted in (not terminal, terminal):
                end = digest({"exhausted": True, "identity_sha256": self.sampler["identity_sha256"]})
                self.sampler["next_batch_sha256"] = end if exhausted else "b" * 64
                self.sampler["next_documents_sha256"] = digest(()) if exhausted else "c" * 64
                self.record.update(sampler_sha256=digest(self.sampler),
                                   next_batch_sha256=self.sampler["next_batch_sha256"])
                if exhausted != terminal:
                    with self.assertRaisesRegex(ValueError, "sampler"):
                        self.write()
                else:
                    self.assertEqual(self.read(self.write()).sampler_state, self.sampler)

    def test_integrity_before_tensor_allocation_and_pinned_invalid_payload(self):
        pin = self.write()
        data = self.path.read_bytes()
        changed = data[:-4] + struct.pack("<f", 63.)
        self.path.write_bytes(changed)
        with patch.object(torch, "frombuffer", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                self.read(pin)
        with self.assertRaisesRegex(ValueError, "AdamW step"):
            self.read(sha256(changed).hexdigest())
        for altered in (data + b"\0", data[:-1], data.replace(b'"update":64', b'"update":65'),
                        b"unrecognized format", data[:10]):
            self.path.write_bytes(altered)
            with self.assertRaises(ValueError):
                self.read(sha256(altered).hexdigest())

    def test_reader_refuses_symlink_even_for_exact_bytes(self):
        pin = self.write()
        original = self.path
        self.path = self.path.with_name("alias")
        self.path.symlink_to(original)
        with self.assertRaises(OSError):
            self.read(pin)
