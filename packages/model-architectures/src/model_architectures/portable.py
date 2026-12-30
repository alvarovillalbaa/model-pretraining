"""One bounded weight format and deterministic token-prefix recomputation cache."""

from dataclasses import dataclass
import hashlib
import json
import re

from .attention import Parameters, _validate, evaluate


MAX_MODEL_BYTES = 1024 * 1024


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False, ensure_ascii=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _sha(value):
    if type(value) is not str or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("expected a lowercase SHA-256 identity")


def _parameters(params):
    return _validate((0,), (0,), ((True,),), (-100,), params)


def model_config(params):
    _parameters(params)
    return {"family": "two-layer-causal/v1", "vocab_size": params.vocab_size,
            "max_positions": params.max_positions, "dimension": params.dimension,
            "layers": 2, "attention": "single_head", "activation": "tanh_residual",
            "normalization": "none", "precision": "python-float64",
            "cache": "token_prefix_recompute/v1"}


def _tokenizer(reference):
    if type(reference) is not dict or set(reference) != {"revision", "sha256"}:
        raise ValueError("explicit tokenizer revision and raw content hash required")
    _sha(reference["sha256"])
    revision = reference["revision"]
    if type(revision) is not str or not revision.strip() or len(revision.encode("utf-8")) > 256:
        raise ValueError("tokenizer revision must contain 1..256 UTF-8 bytes")


def forward(token_ids, params):
    """Full causal forward without loss; no padding or implicit token policy."""
    _parameters(params)
    if type(token_ids) not in (tuple, list) or not 1 <= len(token_ids) <= params.max_positions:
        raise ValueError("nonempty prompt must fit the declared context")
    n = len(token_ids)
    return evaluate(token_ids, tuple(range(n)),
                    tuple(tuple(k <= q for k in range(n)) for q in range(n)),
                    (-100,) * n, params, gradient=False)


def parameter_identity(params):
    return _digest({"config": model_config(params), "values": list(params.values)})


@dataclass(frozen=True)
class TokenCache:
    """Immutable prefix only. It recomputes attention, and is not a KV speedup."""
    parameter_sha256: str
    tokens: tuple[int, ...]


def cached_forward(new_tokens, params, cache=None):
    identity = parameter_identity(params)
    if type(new_tokens) not in (tuple, list) or not new_tokens:
        raise ValueError("append at least one token")
    prefix = ()
    if cache is not None:
        if type(cache) is not TokenCache or cache.parameter_sha256 != identity or type(cache.tokens) is not tuple:
            raise ValueError("cache does not belong to these exact weights/configuration")
        prefix = cache.tokens
    tokens = prefix + tuple(new_tokens)
    result = forward(tokens, params)
    return result.logits[-len(new_tokens):], TokenCache(identity, tokens)


def _generation_request(prompt, params, max_new_tokens, eos_id):
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if type(prompt) not in (list, tuple) or not prompt or len(prompt) + max_new_tokens > params.max_positions:
        raise ValueError("prompt plus requested output must fit context")
    if eos_id is not None and (type(eos_id) is not int or not 0 <= eos_id < params.vocab_size):
        raise ValueError("EOS must be a vocabulary ID")


def generate(prompt, params, *, max_new_tokens, eos_id=None):
    """Greedy decoding; ties select the lowest token ID and EOS is included."""
    _parameters(params)
    _generation_request(prompt, params, max_new_tokens, eos_id)
    logits, cache = cached_forward(prompt, params)
    output = []
    for index in range(max_new_tokens):
        token = max(range(params.vocab_size), key=lambda item: logits[-1][item])
        output.append(token)
        if token == eos_id:
            break
        if index + 1 < max_new_tokens:
            logits, cache = cached_forward((token,), params, cache)
    return tuple(output)


def serialize_model(params, tokenizer, *, checkpoint_sha256=None, run_identity_sha256=None):
    """Weights/config and external identities only; optimizer/RNG state is excluded."""
    _tokenizer(tokenizer)
    for identity in (checkpoint_sha256, run_identity_sha256):
        if identity is not None:
            _sha(identity)
    if (checkpoint_sha256 is None) != (run_identity_sha256 is None):
        raise ValueError("checkpoint and run lineage must both be present or both absent")
    payload = {"schema": "tiny-causal-weights/v1", "config": model_config(params),
               "tokenizer": dict(tokenizer), "parameters": list(params.values),
               "source": {"checkpoint_sha256": checkpoint_sha256,
                          "run_identity_sha256": run_identity_sha256}}
    raw = _canonical(payload) + b"\n"
    if len(raw) > MAX_MODEL_BYTES:
        raise ValueError("model exceeds the 1 MiB portable-format bound")
    return raw


@dataclass(frozen=True)
class LoadedModel:
    parameters: Parameters
    tokenizer_revision: str
    tokenizer_sha256: str
    checkpoint_sha256: str | None
    run_identity_sha256: str | None
    artifact_sha256: str


def load_model(raw, *, expected_sha256, expected_tokenizer, expected_config=None):
    if type(raw) is not bytes or len(raw) > MAX_MODEL_BYTES:
        raise ValueError("portable model must be bytes of at most 1 MiB")
    _sha(expected_sha256)
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("portable model content hash mismatch")
    _tokenizer(expected_tokenizer)

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def invalid(_value):
        raise ValueError("nonfinite JSON constant")

    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=invalid)
        if type(data) is not dict or set(data) != {"schema", "config", "tokenizer", "source", "parameters"} or data["schema"] != "tiny-causal-weights/v1":
            raise ValueError("expected tiny-causal-weights/v1")
        _tokenizer(data["tokenizer"])
        if data["tokenizer"] != expected_tokenizer:
            raise ValueError("tokenizer identity mismatch")
        config = data["config"]
        if type(config) is not dict or type(data["parameters"]) is not list:
            raise ValueError("configuration and parameter array required")
        params = Parameters(config["vocab_size"], config["max_positions"], config["dimension"], tuple(data["parameters"]))
        if config != model_config(params) or any(type(config[key]) is not type(value) for key, value in model_config(params).items()):
            raise ValueError("unsupported configuration/weight shape")
        if expected_config is not None and _canonical(config) != _canonical(expected_config):
            raise ValueError("architecture configuration mismatch")
        source = data["source"]
        if type(source) is not dict or set(source) != {"checkpoint_sha256", "run_identity_sha256"}:
            raise ValueError("invalid model lineage")
        for identity in source.values():
            if identity is not None:
                _sha(identity)
        if (source["checkpoint_sha256"] is None) != (source["run_identity_sha256"] is None):
            raise ValueError("incomplete model lineage")
        return LoadedModel(params, expected_tokenizer["revision"], expected_tokenizer["sha256"],
                           source["checkpoint_sha256"], source["run_identity_sha256"], expected_sha256)
    except (UnicodeError, KeyError, TypeError, OverflowError, RecursionError) as error:
        raise ValueError("invalid portable model") from error
