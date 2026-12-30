"""Offline schedule, packed objective and restart checks for the 300M reference."""

import math
import re
from itertools import zip_longest

from .replay import digest


# Pin the complete independent model-architectures.family/v1 inventory, including
# the embedding alias and the name and dimensions of every trainable tensor.
MANIFEST_SHA256 = "16cd159d5ef9215e58201a787f448450b87f7749eca696dc10669a906c020f91"
_SCHEDULES = {
    # updates, non-padding tokens per update, context, checkpoint cadence, eval cadence
    "lab-300m-pretrain-smoke-v001": (128, 8192, 512, 64, None),
    "lab-300m-pretrain-pilot-v001": (2048, 65536, 2048, 256, 128),
}


def validate_recipe(recipe: dict, manifest: dict) -> dict:
    """Resolve the two published reference schedules. No filesystem or dispatch access."""
    if type(manifest) is not dict or digest(manifest) != MANIFEST_SHA256:
        raise ValueError("the approved lab-300m tensor inventory is required")
    if (type(recipe) is not dict or recipe.get("stage") != "pretrain"
            or type(recipe.get("experiment_id")) is not str
            or recipe["experiment_id"] not in _SCHEDULES
            or digest(recipe.get("model")) != digest(manifest["model"])):
        raise ValueError("unknown experiment or model mismatch")
    updates, batch, length, interval, evaluate = _SCHEDULES[recipe["experiment_id"]]
    training = recipe.get("training")
    saving = recipe.get("checkpointing")
    if (type(training) is not dict or type(saving) is not dict
            or digest(training) != digest({"tokens_target": updates * batch,
                                           "global_batch_tokens": batch, "sequence_length": length})
            or type(saving.get("interval_steps")) is not int or saving["interval_steps"] != interval):
        raise ValueError("token exposure or checkpoint cadence differs from the reference")
    return {
        "schema": "model-pretraining.reference-schedule/v1", "recipe_sha256": digest(recipe),
        "model_manifest_sha256": MANIFEST_SHA256, "parameters": manifest["parameters"],
        "updates": updates, "tokens_target": updates * batch, "global_batch_tokens": batch,
        "sequence_length": length, "checkpoint_steps": list(range(interval, updates + 1, interval)),
        "evaluation_steps": list(range(evaluate, updates + 1, evaluate)) if evaluate else [],
    }


def packed_targets(tokens, *, eos_id, pad_id, vocab_size=65536):
    """Derive document-local next-token labels, causal windows and RoPE positions.

    An EOS belongs to the preceding document. Its incoming edge is scored and
    its outgoing edge is suppressed. A final unterminated fragment is allowed.
    """
    if type(vocab_size) is not int or not 3 <= vocab_size <= 65536:
        raise ValueError("unsupported operator vocabulary")
    if type(tokens) not in (tuple, list) or not 1 <= len(tokens) <= 2048:
        raise ValueError("expected a packed sequence of 1 to 2048 tokens")
    if (eos_id == pad_id or any(type(t) is not int or not 0 <= t < vocab_size
                               for t in (eos_id, pad_id, *tokens))):
        raise ValueError("invalid token or special ID")
    labels, starts, positions = [], [], []
    start = count = 0
    for i, current in enumerate(tokens):
        if current == pad_id:
            starts.append(None)
            positions.append(None)
            labels.append(None)
            continue
        if i != count:
            raise ValueError("padding must be a suffix")
        if current == eos_id and i == start:
            raise ValueError("empty document before EOS")
        count += 1
        starts.append(start)
        positions.append(i - start)
        following = tokens[i + 1] if i + 1 < len(tokens) else pad_id
        labels.append(following if current != eos_id and following != pad_id else None)
        if current == eos_id:
            start = i + 1
    return {"labels": labels, "attention_starts": starts, "positions": positions,
            "non_padding_tokens": count, "eos_targets": labels.count(eos_id)}


def packed_loss(tokens, logits, *, eos_id, pad_id, vocab_size=65536, gradient=None):
    """Consume one logit row per input position, streaming loss-sum gradients if requested."""
    layout = packed_targets(tokens, eos_id=eos_id, pad_id=pad_id, vocab_size=vocab_size)
    if gradient is not None and not callable(gradient):
        raise ValueError("gradient must be a (position, row) callback")
    losses = []
    missing = object()
    for i, (target, row) in enumerate(zip_longest(layout["labels"], logits, fillvalue=missing)):
        if target is missing or row is missing:
            raise ValueError("expected one logit row per input token")
        if target is None:
            continue
        if (type(row) not in (list, tuple) or len(row) != vocab_size
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in row)):
            raise ValueError("expected finite vocabulary logits at each scored position")
        maximum = max(row)
        masses = [math.exp(value - maximum) for value in row]
        denominator = math.fsum(masses)
        loss = (maximum - row[target]) + math.log(denominator)
        if not math.isfinite(loss):
            raise ValueError("nonfinite next-token loss")
        losses.append(loss)
        if gradient is not None:
            gradient(i, tuple(p / denominator - (j == target) for j, p in enumerate(masses)))
    if not losses:
        raise ValueError("no supervised next-token transitions")
    total = math.fsum(losses)
    return {"loss_sum": total, "mean_loss": total / len(losses), "count": len(losses),
            "non_padding_tokens": layout["non_padding_tokens"], "eos_targets": layout["eos_targets"]}


def evaluate_packed(tokens, *, decoder_factory, eos_id, pad_id, gradient=None):
    """Score the reference model in document order with a new KV cache at each boundary."""
    layout = packed_targets(tokens, eos_id=eos_id, pad_id=pad_id)

    def rows():
        for i, label in enumerate(layout["labels"]):
            if label is None:
                yield None
                continue
            if layout["positions"][i] == 0:
                decoder = decoder_factory()
            yield decoder.extend((tokens[i],))

    return packed_loss(tokens, rows(), eos_id=eos_id, pad_id=pad_id, gradient=gradient)


def training_memory(*, available_bytes, activation_bytes, temporary_bytes, checkpoint_buffer_bytes):
    """Single-device FP32 AdamW accounting with caller-supplied non-parameter bounds."""
    quantities = (available_bytes, activation_bytes, temporary_bytes, checkpoint_buffer_bytes)
    if any(type(n) is not int or n < 0 for n in quantities):
        raise ValueError("provide explicit integer byte bounds")
    vector = 300_459_008 * 4
    requested = 4 * vector + activation_bytes + temporary_bytes + checkpoint_buffer_bytes
    return {"weight_bytes": vector, "gradient_bytes": vector, "optimizer_bytes": 2 * vector,
            "activation_bytes": activation_bytes, "temporary_bytes": temporary_bytes,
            "checkpoint_buffer_bytes": checkpoint_buffer_bytes, "required_bytes": requested,
            "headroom_bytes": available_bytes - requested, "estimated_fit": available_bytes >= requested}


_STATE_DIGESTS = (
    "model_sha256", "tokenizer_sha256", "data_sha256", "rng_sha256",
    "optimizer_sha256", "scheduler_sha256", "gradient_scaler_sha256",
    "pending_gradients_sha256", "next_batch_sha256", "fixed_prompt_logits_sha256",
)


def compare_restart(recipe, manifest, continuous, resumed):
    """Compare independently recorded boundary observations at a scheduled checkpoint."""
    schedule = validate_recipe(recipe, manifest)
    fields = {*_STATE_DIGESTS, "recipe_sha256", "update", "token_cursor", "accumulation_position", "loss"}
    for state in (continuous, resumed):
        if (type(state) is not dict or set(state) != fields
                or state["recipe_sha256"] != schedule["recipe_sha256"]
                or type(state["update"]) is not int or state["update"] not in schedule["checkpoint_steps"]
                or type(state["token_cursor"]) is not int
                or state["token_cursor"] != state["update"] * schedule["global_batch_tokens"]
                or type(state["accumulation_position"]) is not int or state["accumulation_position"] != 0
                or type(state["loss"]) not in (float, int) or not math.isfinite(state["loss"]) or state["loss"] < 0
                or any(type(state[k]) is not str or not re.fullmatch("[0-9a-f]{64}", state[k])
                       for k in _STATE_DIGESTS)):
            raise ValueError("incomplete or incompatible checkpoint boundary observation")
    differences = sorted(k for k in fields if digest(continuous[k]) != digest(resumed[k]))
    return {"schema": "model-pretraining.restart-comparison/v1", "equal": not differences,
            "differences": differences, "continuous_sha256": digest(continuous),
            "resumed_sha256": digest(resumed)}
