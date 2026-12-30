import unittest
from unittest.mock import patch

import torch

from model_architectures.tiled import TiledReference
from model_architectures.torch_dense import build_dense, packed_layout

PIN = "dc9fbd3ab49ca83dd28d3d1ae1adf57239c58c61d840e64a77e4f989c3338bb6"


def layout(ids):
    return packed_layout(torch, torch.tensor([ids]), eos_id=3, pad_id=4, chat_bos_id=6)


class TiledTests(unittest.TestCase):
    def test_chat_keeps_messages_but_separates_examples(self):
        chat = [6, 5, 1, 65, 3, 5, 2, 66, 3]
        pos, mask, valid = layout(chat * 2 + [4])
        self.assertEqual(pos[0].tolist(), list(range(9))*2 + [0])
        self.assertEqual(valid.sum().item(), 18)
        for t in range(19):
            start = (t // 9) * 9
            self.assertEqual(mask[0, 0, t].tolist(), [start <= j <= t < 18 for j in range(19)])

    def test_invalid_boundary(self):
        for bad in ([1, 5, 2], [6], [6, 3], [6, 4], [6, 5, 6, 1], [6, 5, 3, 6]):
            with self.assertRaises(ValueError):
                layout(bad)
        for bos in (4, 3, True, 65536):
            with self.assertRaises(ValueError):
                packed_layout(torch, torch.tensor([[6, 5]]), eos_id=3, pad_id=4, chat_bos_id=bos)

    def test_chat_graph_and_input_device(self):
        model = build_dense(torch, seed=23, tokenizer_sha256=PIN, device="meta")
        with self.assertRaisesRegex(ValueError, "same device"):
            model(torch.tensor([[6, 5]]), chat_bos_id=6)
        ids = torch.empty(1, 128, device="meta", dtype=torch.long)
        self.assertEqual(tuple(model(ids, chat_bos_id=6).shape), (1, 128, 65536))

    def test_matrix_rows_including_partial_tiles(self):
        model = TiledReference(torch, seed=23, tokenizer_sha256=PIN)
        for name, first, last in (("embedding", 65534, 65536), ("layer.1.down", 3, 5),
                                  ("layer.17.k", 0, 2)):
            value = model._weight(name, first, last)
            for i in range(first, last):
                self.assertEqual(tuple(value[i-first].tolist()), model._reference.parameter_row(name, i))

    def test_decoder_preserves_state_if_extension_fails(self):
        model = TiledReference(torch, seed=23, tokenizer_sha256=PIN)
        decoder = model.decoder()
        with patch.object(model, "_hidden", return_value=(torch.ones(1, 1024), ["cache"])), \
                patch.object(model, "_project", side_effect=[torch.zeros(65536),
                                                           torch.full((65536,), float("nan"))]):
            decoder.extend([6])
            with self.assertRaises(ValueError):
                decoder.extend([65])
            self.assertEqual(decoder._size, 1)
            with self.assertRaises(ValueError):
                decoder.extend([65] * 2048)
