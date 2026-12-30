"""CPU inference with bounded initial or exported weight tiles."""
from array import array

from .dense import DenseReference, _token
from .family import manifest
from .torch_dense import _attend, _rms, _rope, _rotations, packed_layout

_SHAPES = manifest("lab-300m")["tensors"]
_TILE = 256


def _ids(tokens, remaining=2048):
    if type(tokens) not in (tuple, list) or not 1 <= len(tokens) <= remaining:
        raise ValueError("expected nonempty tokens within the remaining context")
    for item in tokens:
        _token(item)
    return tuple(tokens)


class _TiledModel:
    def decoder(self):
        return _Cached(self)

    def forward(self, tokens):
        return self.decoder().extend(tokens)

    def _last_logits(self, hidden):
        return self._project("embedding", hidden[-1])

    def _linear(self, x, tile):
        return x @ tile.T

    def _project(self, name, x):
        rows, _ = _SHAPES[name]
        output = x.new_empty((*x.shape[:-1], rows))
        for first in range(0, rows, _TILE):
            stop = min(first + _TILE, rows)
            output[..., first:stop] = self._linear(x, self._weight(name, first, stop))
        return output

    def _hidden(self, ids, positions, allowed, previous=None):
        torch = self._torch
        x = self._embed(ids).unsqueeze(0)
        rotation = _rotations(torch, positions, x.dtype)
        cache = []
        for i in range(20):
            prefix = f"layer.{i + 1}."
            norm = _rms(torch, x, self._norm(prefix + "attn_norm"))
            q, k, v = (self._project(prefix + name, norm) for name in ("q", "k", "v"))
            query = _rope(torch, q.view(1, len(ids), 8, 128).transpose(1, 2), rotation)
            key = _rope(torch, k.view(1, len(ids), 2, 128).transpose(1, 2), rotation)
            value = v.view(1, len(ids), 2, 128).transpose(1, 2)
            if previous:
                key = torch.cat((previous[i][0], key), dim=2)
                value = torch.cat((previous[i][1], value), dim=2)
            if previous is not None:
                cache.append((key, value))
            # Slice the query axis to bound the number of attention scores in flight.
            context = torch.empty_like(x)
            for start in range(0, len(ids), 64):
                part = slice(start, start + 64)
                context[:, part] = _attend(torch, query[:, :, part], key, value, allowed[:, :, part])
            x += self._project(prefix + "o", context)
            norm = _rms(torch, x, self._norm(prefix + "ffn_norm"))
            gate = torch.nn.functional.silu(self._project(prefix + "gate", norm))
            gate.mul_(self._project(prefix + "up", norm))
            x += self._project(prefix + "down", gate)
        return _rms(torch, x, self._norm("final_norm"))[0], cache

    def logit_tiles(self, tokens, *, eos_id, pad_id, chat_bos_id=None):
        """Yield (vocabulary offset, [positions, tile]) without storing full logits."""
        torch = self._torch
        ids = _ids(tokens)
        inputs = torch.tensor([ids], device="cpu", dtype=torch.long)
        positions, allowed, valid = packed_layout(torch, inputs, eos_id=eos_id, pad_id=pad_id,
                                                 chat_bos_id=chat_bos_id)
        hidden, _ = self._hidden(ids, positions, allowed)
        hidden.masked_fill_(~valid[0, :, None], 0)
        for start in range(0, 65536, _TILE):
            logits = hidden @ self._weight("embedding", start, start + _TILE).T
            if not torch.isfinite(logits).all().item():
                raise ValueError("nonfinite reference output")
            yield start, logits


class TiledReference(_TiledModel):
    """Read the same signed integer rows as DenseReference, one projection at a time."""

    def __init__(self, torch, *, seed, tokenizer_sha256):
        self._torch = torch
        self._reference = DenseReference(seed=seed, tokenizer_sha256=tokenizer_sha256)

    def initialization(self):
        return self._reference.initialization()

    def _norm(self, name):
        return 1.0

    def _embed(self, ids):
        return self._torch.tensor([self._reference.parameter_row("embedding", i) for i in ids],
                                  device="cpu", dtype=self._torch.float64)

    def _weight(self, name, start, stop):
        torch = self._torch
        raw = array("h")
        for i in range(start, stop):
            raw.extend(self._reference._row(name, i))
        return (torch.frombuffer(raw, dtype=torch.int16).reshape(stop - start, -1)
                .to(torch.float64).mul_(self._reference._scale(name)))


class TiledWeights(_TiledModel):
    """Use only the selected artifact, including trained norm scales and the tied readout."""

    def __init__(self, torch, descriptor, read_at, *, expected_sha256, checkpoint_sha256,
                 tokenizer_sha256, dtype=None):
        from .weight_tiles import WeightTiles

        self._torch = torch
        self._dtype = torch.float32 if dtype is None else dtype
        if self._dtype not in (torch.float32, torch.float64):
            raise ValueError("use FP32 for export replay or FP64 for the numerical control")
        self._tiles = WeightTiles(torch, descriptor, read_at, expected_sha256=expected_sha256,
                                  checkpoint_sha256=checkpoint_sha256, tokenizer_sha256=tokenizer_sha256)

    def verify(self):
        return self._tiles.verify()

    def _norm(self, name):
        return self._tiles.tile(name, 0).to(self._dtype)

    def _embed(self, ids):
        # Copy selected rows so each request retains at most one embedding tile.
        embedded = self._torch.empty((len(ids), 1024), device="cpu", dtype=self._dtype)
        by_tile = {}
        for index, token in enumerate(ids):
            first = (token // _TILE) * _TILE
            by_tile.setdefault(first, []).append((index, token - first))
        for first, locations in by_tile.items():
            tile = self._tiles.tile("embedding", first)
            for index, offset in locations:
                embedded[index].copy_(tile[offset])
        return embedded

    def _weight(self, name, start, stop):
        tile = self._tiles.tile(name, start)
        if tile.shape[0] != stop - start:
            raise ValueError("unexpected projection tile length")
        return tile.to(self._dtype)

    def _linear(self, x, tile):
        # A singleton switches CPU matmul to a different reduction. Use two
        # identical rows to keep FP32 decode on the same matrix path as prefill.
        if self._dtype == self._torch.float32 and x.shape[-2] == 1:
            pair = x.expand(*x.shape[:-2], 2, x.shape[-1]).contiguous()
            return (pair @ tile.T)[..., :1, :]
        return x @ tile.T

    def _last_logits(self, hidden):
        # Preserve the graph's matrix reduction on prefill. Discard earlier rows
        # within each tile so memory stays bounded by one vocabulary block.
        output = hidden.new_empty(65536)
        for start in range(0, 65536, _TILE):
            tile = self._weight("embedding", start, start + _TILE)
            output[start:start + _TILE] = self._linear(hidden, tile)[-1]
        return output


class _Cached:
    def __init__(self, model):
        self._model = model
        self._cache = []
        self._size = 0

    def extend(self, tokens):
        model = self._model
        torch = model._torch
        ids = _ids(tokens, 2048 - self._size)
        end = self._size + len(ids)
        positions = torch.arange(self._size, end, device="cpu").unsqueeze(0)
        allowed = torch.arange(end, device="cpu") <= positions[:, None, :, None]
        hidden, cache = model._hidden(ids, positions, allowed, self._cache)
        result = model._last_logits(hidden)
        if not torch.isfinite(result).all().item():
            raise ValueError("nonfinite reference output")
        # A failed extension must leave the preceding request state intact.
        values = tuple(result.tolist())
        self._cache, self._size = cache, end
        return values
