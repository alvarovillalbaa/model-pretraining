"""Opt-in differentiable lab-300m graph. The caller supplies the tensor backend."""

import math

from .dense import DenseReference
from .family import manifest


def packed_layout(torch, token_ids, *, eos_id, pad_id, chat_bos_id=None):
    """Reset on EOS for documents or only at conversation BOS for packed chats."""
    if (not torch.is_tensor(token_ids) or token_ids.dtype != torch.long or token_ids.ndim != 2
            or token_ids.shape[0] < 1 or not 1 <= token_ids.shape[1] <= 2048):
        raise ValueError("expected int64 [batch, length] with 1 to 2048 positions")
    if eos_id == pad_id or any(type(i) is not int or not 0 <= i < 65536 for i in (eos_id, pad_id)):
        raise ValueError("distinct vocabulary EOS and padding IDs required")
    valid = token_ids != pad_id
    eos = token_ids == eos_id
    if chat_bos_id is None:
        start = torch.cat((torch.ones_like(eos[:, :1]), eos[:, :-1]), dim=1)
    else:
        if (type(chat_bos_id) is not int or not 0 <= chat_bos_id < 65536
                or chat_bos_id in (eos_id, pad_id)):
            raise ValueError("distinct chat BOS token required")
        start = token_ids == chat_bos_id
    if token_ids.device.type != "meta":
        if ((token_ids < 0) | (token_ids >= 65536)).any().item():
            raise ValueError("token outside the pinned vocabulary")
        if (valid[:, 1:] & ~valid[:, :-1]).any().item() or (start & eos).any().item():
            raise ValueError("expected nonempty documents followed by suffix padding")
        if chat_bos_id is not None and (
                not start[:, 0].all().item() or (start[:, 1:] & ~eos[:, :-1]).any().item()
                or (start[:, :-1] & (eos[:, 1:] | ~valid[:, 1:])).any().item()
                or start[:, -1].any().item()):
            raise ValueError("expected each chat to begin with BOS and contain a message")
    index = torch.arange(token_ids.shape[1], dtype=torch.long, device=token_ids.device)
    left = (start.long() * index).cummax(dim=1).values
    positions = (index - left).masked_fill(~valid, 0)
    allowed = (index <= index[:, None]) & (index >= left[:, :, None])
    allowed = allowed & valid[:, :, None] & valid[:, None, :]
    return positions, allowed[:, None, :, :], valid


def _working(torch, x):
    return x.float() if x.dtype == torch.bfloat16 else x


def _rms(torch, x, weight):
    value = _working(torch, x)
    normalized = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1e-5)
    return (normalized * weight).to(x.dtype)


def _rotations(torch, positions, dtype):
    compute = torch.float32 if dtype == torch.bfloat16 else dtype
    frequency = 10000.0 ** (-torch.arange(0, 128, 2, dtype=compute, device=positions.device) / 128)
    angles = positions[:, None, :, None] * frequency
    return angles.cos(), angles.sin()


def _rope(torch, x, rotation):
    c, s = rotation
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * c - odd * s, odd * c + even * s), dim=-1).flatten(-2).to(x.dtype)


def _attention(torch, q, k, v, rotation, allowed):
    """Project [batch, length, features] into eight queries and two KV heads."""
    batch, length, _ = q.shape
    queries = _rope(torch, q.reshape(batch, length, 8, 128).transpose(1, 2), rotation)
    keys = _rope(torch, k.reshape(batch, length, 2, 128).transpose(1, 2), rotation)
    values = v.reshape(batch, length, 2, 128).transpose(1, 2)
    return _attend(torch, queries, keys, values, allowed)


def _attend(torch, queries, keys, values, allowed):
    """Attention over either the full sequence or a cached prefix plus new positions."""
    batch, _, length, _ = queries.shape
    keys = keys.repeat_interleave(4, dim=1)
    values = values.repeat_interleave(4, dim=1)
    scores = _working(torch, queries) @ _working(torch, keys).transpose(-1, -2) / math.sqrt(128)
    # A padded query has no keys. Use a finite floor and remove all masked
    # probabilities again so its output and derivatives are exactly zero.
    scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    weights = scores.softmax(dim=-1).masked_fill(~allowed, 0)
    attended = weights @ _working(torch, values)
    return attended.transpose(1, 2).reshape(batch, length, 1024).to(queries.dtype)


def _copy_rows(torch, reference, name, target, first=0):
    """Copy one bounded tile of initial coordinates without a second full state."""
    data = (reference.parameter_row(name) if target.ndim == 1 else
            [reference.parameter_row(name, i) for i in range(first, first + target.shape[0])])
    target.copy_(torch.tensor(data, device="cpu", dtype=target.dtype))


def build_dense(torch, *, seed, tokenizer_sha256, device, dtype=None):
    """Construct the exact reference with either real storage or explicit meta tensors."""
    device = torch.device(device)
    dtype = torch.float32 if dtype is None else dtype
    if dtype not in (torch.float32, torch.float64, torch.bfloat16):
        raise ValueError("use float32, float64 or bfloat16")
    reference = DenseReference(seed=seed, tokenizer_sha256=tokenizer_sha256)
    inventory = manifest("lab-300m")
    shapes = inventory["tensors"]
    functional = torch.nn.functional

    def parameter(name):
        tensor = torch.empty(shapes[name], device=device, dtype=dtype)
        if device.type != "meta":
            if tensor.ndim == 1:
                _copy_rows(torch, reference, name, tensor)
            else:
                for start in range(0, tensor.shape[0], 32):
                    _copy_rows(torch, reference, name, tensor[start:start + 32], start)
        return torch.nn.Parameter(tensor)

    class Dense(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = parameter("embedding")
            self.final_norm = parameter("final_norm")
            self.layer = torch.nn.ModuleDict()
            for i in range(1, 21):
                prefix = f"layer.{i}."
                self.layer[str(i)] = torch.nn.ParameterDict({
                    key.removeprefix(prefix): parameter(key) for key in shapes if key.startswith(prefix)
                })
            actual = {name: list(p.shape) for name, p in self.named_parameters() if p.requires_grad}
            if actual != shapes or sum(p.numel() for p in self.parameters()) != inventory["parameters"]:
                raise ValueError("mismatch between trainable graph and frozen shape inventory")

        @property
        def readout(self):
            return self.embedding

        def initialization(self):
            return reference.initialization()

        def forward(self, token_ids, *, eos_id=3, pad_id=4, chat_bos_id=None):
            if not torch.is_tensor(token_ids) or token_ids.device != self.embedding.device:
                raise ValueError("inputs and parameters must be on the same device")
            positions, allowed, valid = packed_layout(torch, token_ids, eos_id=eos_id, pad_id=pad_id,
                                                     chat_bos_id=chat_bos_id)
            x = functional.embedding(token_ids, self.embedding)
            rotation = _rotations(torch, positions, x.dtype)
            for block in self.layer.values():
                norm = _rms(torch, x, block["attn_norm"])
                q, k, v = (functional.linear(norm, block[name]) for name in ("q", "k", "v"))
                x = x + functional.linear(_attention(torch, q, k, v, rotation, allowed), block["o"])
                norm = _rms(torch, x, block["ffn_norm"])
                hidden = functional.silu(functional.linear(norm, block["gate"])) * functional.linear(norm, block["up"])
                x = x + functional.linear(hidden, block["down"])
            logits = functional.linear(_rms(torch, x, self.final_norm), self.readout)
            return logits.masked_fill(~valid.unsqueeze(-1), 0)

    return Dense()
