"""Use an existing PyTorch runtime. Full-size tensors stay on the meta device."""

import unittest

import torch

from model_architectures import dense, torch_dense
from model_architectures.family import manifest


PIN = "dc9fbd3ab49ca83dd28d3d1ae1adf57239c58c61d840e64a77e4f989c3338bb6"


class DifferentiableReference(unittest.TestCase):
    def test_entire_meta_graph_in_both_directions(self):
        model = torch_dense.build_dense(torch, seed=23, tokenizer_sha256=PIN, device="meta")
        shapes = manifest("lab-300m")["tensors"]
        self.assertEqual({k: list(v.shape) for k, v in model.state_dict().items()}, shapes)
        self.assertEqual(len(shapes), 182)
        self.assertIs(model.embedding, model.readout)
        self.assertEqual(model.initialization(), dense.DenseReference(seed=23, tokenizer_sha256=PIN).initialization())
        logits = model(torch.empty(2, 512, device="meta", dtype=torch.long))
        self.assertEqual(tuple(logits.shape), (2, 512, 65536))
        self.assertEqual(logits.device.type, "meta")
        logits[0, 0, 0].backward()
        self.assertEqual(sum(p.grad.numel() for p in model.parameters()), 300459008)
        self.assertTrue(all(p.grad.is_meta and p.grad.shape == p.shape for p in model.parameters()))

    def test_initialization_tiles_are_exact(self):
        reference = dense.DenseReference(seed=23, tokenizer_sha256=PIN)
        block = torch.empty(2, 1024, dtype=torch.float32)
        torch_dense._copy_rows(torch, reference, "embedding", block, 65534)
        for i in range(2):
            self.assertEqual(tuple(block[i].tolist()), reference.parameter_row("embedding", 65534 + i))
        torch_dense._copy_rows(torch, reference, "final_norm", block[0])
        self.assertTrue(block[0].eq(1).all().item())

    def test_layout_and_padding(self):
        tokens = torch.tensor([[6, 65, 3, 6, 5, 3, 4], [6, 66, 3, 4, 4, 4, 4]])
        position, allowed, valid = torch_dense.packed_layout(torch, tokens, eos_id=3, pad_id=4)
        self.assertEqual(position.tolist(), [[0, 1, 2, 0, 1, 2, 0], [0, 1, 2, 0, 0, 0, 0]])
        self.assertEqual(valid.sum().item(), 9)
        self.assertEqual(allowed[0, 0, 4].tolist(), [False, False, False, True, True, False, False])
        self.assertFalse(allowed[1, 0, 3:].any().item())
        self.assertFalse(allowed[0, 0, :, 6].any().item())

    def test_invalid_layouts(self):
        for invalid in ([[3]], [[5, 3, 3]], [[1, 4, 2]], [[-1]], [[65536]], [[0.0]], [1], [[1] * 2049]):
            with self.assertRaises(ValueError):
                torch_dense.packed_layout(torch, torch.tensor(invalid), eos_id=3, pad_id=4)
        with self.assertRaises(ValueError):
            torch_dense.build_dense(torch, seed=23, tokenizer_sha256=PIN, device="meta", dtype=torch.int8)

    def test_reference_norm_and_attention(self):
        ids = torch.tensor([[6, 65, 3, 6, 3, 4]])
        positions, allowed, _ = torch_dense.packed_layout(torch, ids, eos_id=3, pad_id=4)
        rotation = torch_dense._rotations(torch, positions, torch.float64)
        source = torch.arange(6 * 1024, dtype=torch.float64).reshape(1, 6, 1024) * 0.1
        q = source.sin().requires_grad_()
        k = source[..., :256].cos().requires_grad_()
        v = (source[..., :256] / 100).requires_grad_()
        scales = torch.linspace(0.5, 1.5, 1024, dtype=q.dtype)
        observed = torch_dense._rms(torch, q, scales)[0, 1]
        expected = dense._rms(q[0, 1].tolist(), scales.tolist())
        torch.testing.assert_close(observed, torch.tensor(expected, dtype=q.dtype), rtol=0, atol=1e-12)
        context = torch_dense._attention(torch, q, k, v, rotation, allowed)
        for index, start in enumerate((0, 0, 0, 3, 3)):
            query = dense._rope(q[0, index].tolist(), index - start)
            history = [(dense._rope(k[0, i].tolist(), i - start), v[0, i].tolist())
                       for i in range(start, index + 1)]
            reference = torch.tensor(dense._attention(query, history), dtype=q.dtype)
            torch.testing.assert_close(context[0, index], reference, rtol=0, atol=1e-12)
        self.assertTrue(context[0, -1].eq(0).all().item())
        context[0, 1].sum().backward()
        for t in (q, k, v):
            self.assertTrue(torch.isfinite(t.grad).all().item())
            self.assertTrue(t.grad[0, :2].abs().sum().item() > 0)
            self.assertTrue(t.grad[0, 2:].eq(0).all().item())

    def test_suffix_and_previous_document_do_not_change_context(self):
        ids = torch.tensor([[6, 65, 3, 6, 65, 3, 4]])
        positions, allowed, _ = torch_dense.packed_layout(torch, ids, eos_id=3, pad_id=4)
        rotation = torch_dense._rotations(torch, positions, torch.float32)
        q = torch.ones(1, 7, 1024)
        k = torch.ones(1, 7, 256)
        v = torch.ones_like(k)
        before = torch_dense._attention(torch, q, k, v, rotation, allowed)
        v[0, 2] += 100
        after = torch_dense._attention(torch, q, k, v, rotation, allowed)
        self.assertTrue(torch.equal(before[0, :2], after[0, :2]))
        self.assertFalse(torch.equal(before[0, 2], after[0, 2]))
        self.assertTrue(torch.equal(before[0, 3:], after[0, 3:]))


if __name__ == "__main__":
    unittest.main()
