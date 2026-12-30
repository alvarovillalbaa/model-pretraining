"""Standalone authored optimizer/resume example; no architecture package needed."""

import hashlib
from pathlib import Path

from model_pretraining import ObjectiveResult, RunConfig, Trainer


def objective(parameters, batch, rng):
    errors = [parameters[0] - record["payload"] for record in batch]
    return ObjectiveResult(sum(error**2 for error in errors), len(errors), (sum(2*error for error in errors),))


records = [{"id": str(i), "payload": float(i % 3)} for i in range(7)]
context = {"backend": "authored-quadratic/v1", "backend_package_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "model_config": {"parameters": 1}, "tokenizer": {"revision": "not-applicable/v1", "sha256": hashlib.sha256(b"no tokenizer").hexdigest()}}
config = RunConfig()
original = Trainer((0.25,), records, objective, config=config, context=context)
prefix = original.advance(3)
checkpoint = original.checkpoint_bytes()
resumed = Trainer.restore(checkpoint, expected_sha256=hashlib.sha256(checkpoint).hexdigest(),
    initial_parameters=(0.25,), records=records, objective=objective, config=config, context=context)
assert resumed.advance(5) == original.advance(5)
assert resumed.checkpoint_bytes() == original.checkpoint_bytes()
print({"status": "passed", "micro_steps": 8, "parameters": resumed.parameters})
