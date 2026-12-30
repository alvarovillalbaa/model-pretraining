"""Request-local decoding policies for the 65,536-way December CPU reference."""

import math
import random
import sys


_VOCAB = 65536
_CONTEXT = 2048


def _integer(value, low, high, field):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{field} must be an integer in [{low}, {high}]")


def _finite(value):
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def _tokens(values, field):
    if type(values) not in (tuple, list, range, set, frozenset) or len(values) > _VOCAB:
        raise ValueError(f"{field} must be a bounded token collection")
    for token in values:
        _integer(token, 0, _VOCAB - 1, field)
    return frozenset(values)


def _stops(sequences):
    if type(sequences) not in (tuple, list) or len(sequences) > _VOCAB:
        raise ValueError("expected stop sequences")
    result = set()
    total = 0
    for seq in sequences:
        if type(seq) not in (tuple, list) or not 1 <= len(seq) <= _CONTEXT:
            raise ValueError("expected a nonempty stop sequence within the context")
        total += len(seq)
        if total > _VOCAB:
            raise ValueError("stop sequences exceed the token limit")
        _tokens(seq, "stop sequence")
        result.add(tuple(seq))
    return result


def _choose(logits, candidates, temperature, top_k, top_p, rng):
    if (type(logits) not in (list, tuple) or len(logits) != _VOCAB
            or not all(map(_finite, logits))):
        raise ValueError("decoder must supply 65,536 finite logits")
    if temperature == 0:
        return max(candidates, key=lambda i: (logits[i], -i))
    ranked = sorted(candidates, key=lambda i: (-logits[i], i))[:top_k]
    largest = float(logits[ranked[0]])
    weights = [math.exp((float(logits[i]) - largest) / temperature) for i in ranked]
    if top_p < 1:
        target = top_p * math.fsum(weights)
        cumulative = 0.0
        for index, value in enumerate(weights):
            cumulative += value
            if cumulative >= target:
                weights = weights[:index + 1]
                break
    draw = rng.random() * math.fsum(weights)
    last_positive = ranked[0]
    for token, weight in zip(ranked, weights):
        if draw < weight:
            return token
        draw -= weight
        if weight:
            last_positive = token
    return last_positive  # A rounded draw can equal the sum of the masses.


def generate(model, prompt, *, max_new_tokens, cache_tokens=2048, stop_ids=(), stop_sequences=(),
             allowed_ids=None, blocked_ids=(), token_policy=None, stop_policy=None,
             temperature=0.0, top_k=None, top_p=1.0, seed=0):
    """Generate an inclusive token sequence using one new DenseReference decoder.

    The optional token policy receives the entire prefix and returns allowed
    IDs. The optional stop policy sees generated tokens only. Both inputs are
    immutable tuples. The prompt is never truncated or included in the result.
    """
    _integer(cache_tokens, 1, _CONTEXT, "cache_tokens")
    _integer(max_new_tokens, 1, cache_tokens, "max_new_tokens")
    _integer(seed, 0, 2**63 - 1, "seed")
    if type(prompt) not in (tuple, list) or not prompt or len(prompt) + max_new_tokens > cache_tokens:
        raise ValueError("the prompt and generation budget must fit the cache")
    _tokens(prompt, "prompt")
    prompt = tuple(prompt)
    if top_k is not None:
        _integer(top_k, 1, _VOCAB, "top_k")
    if not _finite(temperature) or temperature < 0 or not _finite(top_p) or not 0 < top_p <= 1:
        raise ValueError("expected finite temperature >= 0 and top_p in (0, 1]")
    if any(policy is not None and not callable(policy) for policy in (token_policy, stop_policy)):
        raise ValueError("policies must be callable")
    stops = _tokens(stop_ids, "stop_ids")
    sequences = _stops(stop_sequences)
    lengths = sorted({len(s) for s in sequences})
    allowed = range(_VOCAB) if allowed_ids is None else _tokens(allowed_ids, "allowed_ids")
    blocked = _tokens(blocked_ids, "blocked_ids")
    if blocked:
        allowed = frozenset(allowed) - blocked
    rng = random.Random(seed)
    output = ()
    reason = "length"
    for step in range(max_new_tokens):
        candidates = allowed
        if token_policy is not None:
            requested = _tokens(token_policy(prompt + output), "token_policy result")
            candidates = requested.intersection(allowed)
        if not candidates:
            raise ValueError("token policy leaves no valid continuation")
        if step == 0:
            decoder = model.decoder()
            logits = decoder.extend(prompt)
        else:
            logits = decoder.extend(output[-1:])
        token = _choose(logits, candidates, temperature, top_k, top_p, rng)
        output += (token,)
        if token in stops:
            reason = "stop_id"
            break
        if any(output[-n:] in sequences for n in lengths if n <= len(output)):
            reason = "stop_sequence"
            break
        if stop_policy is not None:
            stop = stop_policy(output)
            if type(stop) is not bool:
                raise ValueError("stop policy must return a boolean")
            if stop:
                reason = "stop_policy"
                break
    return {"schema": "model-architectures.generation/v1", "token_ids": list(output),
            "finish_reason": reason, "prompt_tokens": len(prompt), "generated_tokens": len(output),
            "cached_tokens": len(prompt) + len(output) - 1, "cache_tokens": cache_tokens,
            "temperature": temperature, "top_k": top_k, "top_p": top_p, "seed": seed}
