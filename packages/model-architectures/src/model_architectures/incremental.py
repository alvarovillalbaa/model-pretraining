"""Request-local layer key/value reuse for the bounded causal decoder."""

from copy import copy
import math

from . import attention
from .portable import _generation_request, _parameters


MAX_BATCH_PROMPTS = 8


class KVDecoder:
    """One contiguous, unpadded sequence bound to the supplied weights."""

    def __init__(self, params):
        self._arrays = attention._parameter_arrays(params, _parameters(params))
        self._vocab_size = params.vocab_size
        self._capacity = params.max_positions
        self._scale = 1.0 / math.sqrt(params.dimension)
        self._layers = (([], []), ([], []))

    @property
    def length(self):
        """Number of positions successfully appended."""
        return len(self._layers[0][0])

    def append(self, token):
        """Append one token and return its next-token logits."""
        attention._integer(token, 0, self._vocab_size - 1, "token id")
        if self.length == self._capacity:
            raise ValueError("append exceeds the declared context")
        try:
            logits, updates = self._step(token)
        except (OverflowError, ZeroDivisionError) as error:
            raise ValueError("nonfinite numeric intermediate") from error
        for (keys, values), (key, value) in zip(self._layers, updates):
            keys.append(key)
            values.append(value)
        return logits

    def _fork(self):
        # Share weights and immutable prefix rows. Only the per-layer append lists are copied.
        decoder = copy(self)
        decoder._layers = tuple((keys.copy(), values.copy()) for keys, values in self._layers)
        return decoder

    def _step(self, token):
        arrays = self._arrays
        x = [[embedding + position for embedding, position in
              zip(arrays["token_embedding"][token], arrays["position_embedding"][self.length])]]
        attention._finite(x)
        updates = []
        for layer, (keys, values) in enumerate(self._layers):
            prefix = f"layer{layer}."
            query, key, value = (attention._matmul(x, arrays[prefix + name])[0]
                                 for name in ("q", "k", "v"))
            attention._finite((query, key, value))
            weights = attention._attention_weights(query, [*keys, key], self._scale)
            context = attention._matmul([weights], [*values, value])
            output = attention._matmul(context, arrays[prefix + "o"])
            attention._finite(output)
            preactivation = [[residual + update for residual, update in zip(x[0], output[0])]]
            attention._finite(preactivation)
            x = [[math.tanh(value) for value in preactivation[0]]]
            updates.append((tuple(key), tuple(value)))
        head = attention._matmul(x, arrays["head"])[0]
        logits = tuple(value + bias for value, bias in zip(head, arrays["bias"][0]))
        attention._finite((logits,))
        return logits, updates


def _greedy(decoder, logits, max_new_tokens, eos_id):
    for index in range(max_new_tokens):
        token = max(range(decoder._vocab_size), key=logits.__getitem__)
        yield token
        if token == eos_id or index + 1 == max_new_tokens:
            return
        logits = decoder.append(token)


def iter_generate(prompt, params, *, max_new_tokens, eos_id=None):
    """Yield greedy tokens with request-local KV state and inclusive EOS."""
    decoder = KVDecoder(params)
    _generation_request(prompt, params, max_new_tokens, eos_id)
    for token in prompt:
        logits = decoder.append(token)
    yield from _greedy(decoder, logits, max_new_tokens, eos_id)


def generate_batch(prompts, params, *, max_new_tokens, eos_id=None):
    """Return one greedy sequence per prompt after computing a shared prefix once."""
    if type(prompts) not in (tuple, list) or not 1 <= len(prompts) <= MAX_BATCH_PROMPTS:
        raise ValueError("batch requires 1 to 8 prompts")
    if type(max_new_tokens) not in (tuple, list) or len(max_new_tokens) != len(prompts):
        raise ValueError("batch requires one output budget per prompt")

    decoder = KVDecoder(params)
    lanes = []
    for prompt, budget in zip(prompts, max_new_tokens):
        _generation_request(prompt, params, budget, eos_id)
        tokens = tuple(prompt)
        for token in tokens:
            attention._integer(token, 0, params.vocab_size - 1, "token id")
        lanes.append((tokens, budget))

    prefix_logits = None
    for column in zip(*(tokens for tokens, _ in lanes)):
        if any(token != column[0] for token in column[1:]):
            break
        prefix_logits = decoder.append(column[0])

    outputs = []
    prefix_length = decoder.length
    for tokens, budget in lanes:
        lane = decoder._fork()
        logits = prefix_logits
        for token in tokens[prefix_length:]:
            logits = lane.append(token)
        outputs.append(tuple(_greedy(lane, logits, budget, eos_id)))
    return tuple(outputs)
