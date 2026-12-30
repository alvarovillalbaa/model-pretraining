"""Standalone authored CPU weight round-trip and deterministic greedy example."""

import hashlib

from model_architectures import generate, load_model, make_parameters, serialize_model


tokenizer = {"revision": "authored-ids/v1", "sha256": hashlib.sha256(b"authored vocabulary IDs").hexdigest()}
parameters = make_parameters(8, 8, dimension=3, seed=17)
raw = serialize_model(parameters, tokenizer)
restored = load_model(raw, expected_sha256=hashlib.sha256(raw).hexdigest(), expected_tokenizer=tokenizer)
assert restored.parameters == parameters
assert generate([1, 2], parameters, max_new_tokens=3) == generate([1, 2], restored.parameters, max_new_tokens=3)
print({"status": "passed", "generated_tokens": generate([1, 2], restored.parameters, max_new_tokens=3)})
