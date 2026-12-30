"""Allocation-free tensor inventories for the five December from-scratch designs."""

from dataclasses import dataclass
from math import isfinite, prod


@dataclass(frozen=True)
class Shape:
    layers: int
    width: int
    query_heads: int
    kv_heads: int
    ffn_width: int
    experts: int
    depth_layers: range


FAMILY = {
    "lab-300m": Shape(20, 1024, 8, 2, 2944, 1, range(0)),
    "lab-1b": Shape(20, 2048, 16, 4, 5376, 1, range(0)),
    "lab-3b": Shape(28, 3072, 24, 6, 8192, 1, range(3, 27)),
    "lab-7b": Shape(36, 4096, 32, 8, 11776, 8, range(0)),
    "lab-32b": Shape(62, 6144, 48, 12, 22528, 8, range(11, 53)),
}


def manifest(name: str, *, top_k: int = 1) -> dict:
    """Count unique tensor elements and estimate active weights at half depth participation."""
    if type(name) is not str or name not in FAMILY:
        raise ValueError("unknown model family")
    shape = FAMILY[name]
    if type(top_k) is not int or top_k not in (1, 2) or top_k > shape.experts:
        raise ValueError("unsupported number of selected experts")
    width, hidden = shape.width, shape.ffn_width // shape.experts
    tensors = {"embedding": [65536, width], "final_norm": [width]}
    active_twice = 2 * sum(map(prod, tensors.values()))
    for layer in range(1, shape.layers + 1):
        prefix = f"layer.{layer}."
        block = {
            "attn_norm": [width], "ffn_norm": [width],
            "q": [128 * shape.query_heads, width], "k": [128 * shape.kv_heads, width],
            "v": [128 * shape.kv_heads, width], "o": [width, 128 * shape.query_heads],
        }
        if shape.experts > 1:
            block["expert_gate"] = [shape.experts, width]
        tensors.update({prefix + key: value for key, value in block.items()})
        ffn = {"gate": [hidden, width], "up": [hidden, width], "down": [width, hidden]}
        for expert in range(shape.experts):
            part = prefix if shape.experts == 1 else f"{prefix}expert.{expert}."
            tensors.update({part + key: value for key, value in ffn.items()})
        if layer in shape.depth_layers:
            tensors[prefix + "depth_gate"] = [width]
            active_twice += 2 * width
        used = sum(map(prod, block.values())) + top_k * sum(map(prod, ffn.values()))
        active_twice += used if layer in shape.depth_layers else 2 * used
    total = sum(map(prod, tensors.values()))
    if total < 300_459_008:
        raise ValueError("model below the reference floor")
    model = {
        "name": name, "parameters": total, "initialization": "random",
        "vocab_size": 65536, "tied_embeddings": True, "layers": shape.layers,
        "width": width, "query_heads": shape.query_heads, "kv_heads": shape.kv_heads,
        "head_dim": 128, "ffn_width": shape.ffn_width,
        "architecture": "dense-gqa-rmsnorm-rope-swiglu",
    }
    if shape.experts > 1 or shape.depth_layers:
        model.update(architecture="routed-gqa-rmsnorm-rope-swiglu", experts=shape.experts,
                     top_k=top_k, depth_layers=list(shape.depth_layers))
    return {"schema": "model-architectures.family/v1", "model": model,
            "parameters": total, "active_proxy": active_twice // 2, "tensors": tensors,
            "tied": {"readout": "embedding"}}


def validate_model(model: dict) -> dict:
    """Require the exact recipe, including types and the single tied readout."""
    if type(model) is not dict:
        raise ValueError("model must be an object")
    expected = manifest(model.get("name"), top_k=model.get("top_k", 1))
    template = expected["model"]
    if (model != template or any(type(model[k]) is not type(v) for k, v in template.items())
            or any(type(layer) is not int for layer in model.get("depth_layers", []))):
        raise ValueError("model differs from the specified random-initialization design")
    return expected


def depth_route(scores, threshold):
    """Independent per-token decisions on already-causal scores, in prefix order."""
    def checked(x):
        if type(x) not in (int, float) or not isfinite(x):
            raise ValueError("finite routing scores and a frozen threshold required")
        return x

    cutoff = checked(threshold)
    return tuple(checked(score) >= cutoff for score in scores)
