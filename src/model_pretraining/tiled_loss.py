"""Inference-only next-token loss over a contiguous stream of vocabulary tiles."""
import math


def tiled_loss(torch, tiles, targets, *, vocab_size=65536):
    """Keep only one tile and the sufficient statistics of each scored position."""
    if type(vocab_size) is not int or not 2 <= vocab_size <= 65536:
        raise ValueError("invalid vocabulary size")
    if type(targets) not in (tuple, list) or not 1 <= len(targets) <= 2048:
        raise ValueError("expected one target per input position")
    if any(t is not None and (type(t) is not int or not 0 <= t < vocab_size) for t in targets):
        raise ValueError("invalid target, use None for an unscored edge")
    rows = [i for i, t in enumerate(targets) if t is not None]
    count = len(rows)
    if not count:
        raise ValueError("no supervised edges")
    indices = torch.tensor(rows, device="cpu", dtype=torch.long)
    labels = torch.tensor([targets[i] for i in rows], device="cpu", dtype=torch.long)
    maximum = torch.full((count,), -math.inf, device="cpu", dtype=torch.float64)
    mass = torch.zeros_like(maximum)
    chosen = torch.zeros_like(maximum)
    next_id = 0
    for start, tile in tiles:
        if (type(start) is not int or start != next_id or not torch.is_tensor(tile)
                or tile.device.type != "cpu" or not tile.is_floating_point()
                or tile.ndim != 2 or tile.shape[0] != len(targets)
                or not 1 <= tile.shape[1] <= vocab_size - start):
            raise ValueError("expected contiguous CPU logit tiles matching the target shape")
        next_id += tile.shape[1]
        scores = tile.detach().index_select(0, indices).to(torch.float64)
        if not torch.isfinite(scores).all().item():
            raise ValueError("nonfinite supervised logit")
        inside = (labels >= start) & (labels < next_id)
        chosen[inside] = scores[inside, labels[inside] - start]
        new_max = torch.maximum(maximum, scores.amax(dim=1))
        mass = mass * torch.exp(maximum - new_max) + torch.exp(scores - new_max[:, None]).sum(dim=1)
        maximum = new_max
    if next_id != vocab_size:
        raise ValueError("incomplete vocabulary")
    total = math.fsum(((maximum - chosen) + mass.log()).tolist())
    if not math.isfinite(total):
        raise ValueError("nonfinite loss")
    return {"loss_sum": total, "mean_loss": total / count, "count": count}
