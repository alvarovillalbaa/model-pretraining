"""Opt-in FP32 update adapter. The caller supplies the graph, runtime and authorized batches."""
from dataclasses import asdict
import math

from .reference import MANIFEST_SHA256, packed_targets, training_memory, validate_recipe
from .replay import _integer, _sha, canonical, digest, validate_config


def cosine_rate(config, update):
    validate_config(config)
    _integer(update, 1, config.total_updates, "update")
    if update <= config.warmup_updates:
        return config.learning_rate * update / config.warmup_updates
    fraction = (update - config.warmup_updates) / (config.total_updates - config.warmup_updates)
    ratio = config.final_lr_ratio + (1 - config.final_lr_ratio) * (1 + math.cos(math.pi * fraction)) / 2
    return config.learning_rate * ratio


def prepare_batch(rows, schedule, *, eos_id, pad_id):
    """Freeze document-local labels, including EOS, before the first forward pass."""
    length, budget = schedule["sequence_length"], schedule["global_batch_tokens"]
    if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= budget:
        raise ValueError("expected bounded packed rows")
    batch, count, observed = [], 0, 0
    for row in rows:
        if type(row) not in (tuple, list) or len(row) != length:
            raise ValueError("incorrect packed row width")
        tokens = tuple(row)
        layout = packed_targets(tokens, eos_id=eos_id, pad_id=pad_id)
        occupied = layout["non_padding_tokens"]
        if not occupied or tokens[occupied - 1] != eos_id:
            raise ValueError("a complete document must end each packed row")
        labels = tuple(-100 if item is None else item for item in layout["labels"])
        count += len(labels) - labels.count(-100)
        observed += occupied
        if observed > budget:
            raise ValueError("batch exceeds non-padding budget")
        batch.append((tokens, labels))
    if observed != budget or not count:
        raise ValueError("incomplete non-padding budget")
    return batch, count


def validate_graph(torch, model, manifest, *, seed, tokenizer_sha256):
    """Check all independent trainable tensors and the shared output alias, even on meta."""
    _sha(tokenizer_sha256)
    _integer(seed, 0, 2**63 - 1, "seed")
    expected = {"schema": "model-architectures.dense-init/v1",
                "manifest_sha256": MANIFEST_SHA256, "seed": seed, "tokenizer_sha256": tokenizer_sha256}
    if digest(manifest) != MANIFEST_SHA256 or model.initialization() != canonical(expected):
        raise ValueError("incorrect architecture, seed or tokenizer")
    params = dict(model.named_parameters())
    if (model.readout is not model.embedding or params.get("embedding") is not model.embedding
            or set(params) != set(manifest["tensors"])
            or any(list(p.shape) != manifest["tensors"][name] or p.dtype != torch.float32
                   or p.device != model.embedding.device or not p.requires_grad for name, p in params.items())):
        raise ValueError("parameter, precision or tied embedding mismatch")
    return sum(param.numel() for param in params.values())


def loss_sum(torch, logits, targets):
    """Sum the supervised edges. Normalize once across the complete optimizer batch."""
    if logits.ndim != 3 or logits.shape[:2] != targets.shape or logits.shape[-1] != 65536:
        raise ValueError("reference logits must align with 65536-way targets")
    return torch.nn.functional.cross_entropy(logits.reshape(-1, 65536), targets.reshape(-1),
                                             reduction="sum", ignore_index=-100)


class DenseSteps:
    """One explicit update at a time. No sampler, disk writes, job dispatch or automatic retry."""

    def __init__(self, torch, model, *, recipe, manifest, config, tokenizer_sha256,
                 dataset_sha256, eos_id, pad_id, memory):
        schedule = validate_recipe(recipe, manifest)
        validate_config(config)
        _sha(dataset_sha256)
        if config.total_updates != schedule["updates"]:
            raise ValueError("schedule length differs from the frozen recipe")
        if not training_memory(**memory)["estimated_fit"]:
            raise ValueError("insufficient memory for the declared FP32 envelope")
        validate_graph(torch, model, manifest, seed=config.model_seed, tokenizer_sha256=tokenizer_sha256)
        if model.embedding.device.type == "meta":
            raise ValueError("shape graph only")
        packed_targets([pad_id], eos_id=eos_id, pad_id=pad_id)
        self._spec = {"schedule": schedule, "optimizer": asdict(config), "tokenizer": tokenizer_sha256,
                      "dataset": dataset_sha256, "eos": eos_id, "pad": pad_id,
                      "runtime": str(torch.__version__), "device": str(model.embedding.device),
                      "parameter_order": list(dict(model.named_parameters()))}
        self._pin = digest(self._spec)
        self._config = config
        self._torch = torch
        self._model = model
        self._optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
            betas=(config.beta1, config.beta2), eps=config.epsilon, weight_decay=config.weight_decay,
            foreach=False)
        self._step = 0
        self._pending = False
        self._next_pin = None

    def advance(self, rows, *, expected_batch_sha256):
        """Apply one preselected batch. A failed operation requires restoring a clean boundary."""
        schedule = self._spec["schedule"]
        config = self._config
        if self._pending or self._step >= schedule["updates"]:
            raise ValueError("unresolved update or exhausted schedule")
        batch, count = prepare_batch(rows, schedule, eos_id=self._spec["eos"], pad_id=self._spec["pad"])
        if len(batch) != config.batch_size * config.accumulation_steps:
            raise ValueError("microbatch or accumulation count mismatch")
        if (digest([tokens for tokens, _ in batch]) != expected_batch_sha256
                or self._next_pin is not None and self._next_pin != expected_batch_sha256):
            raise ValueError("unexpected batch order or content")
        self._pending = True
        torch, model, optim = self._torch, self._model, self._optimizer
        rate = cosine_rate(config, self._step + 1)
        for group in optim.param_groups:
            group["lr"] = rate
        model.train()
        optim.zero_grad(set_to_none=True)
        device = model.embedding.device
        total = 0.0
        for start in range(0, len(batch), config.batch_size):
            tokens, labels = zip(*batch[start:start + config.batch_size])
            logits = model(torch.tensor(tokens, device=device, dtype=torch.long),
                           eos_id=self._spec["eos"], pad_id=self._spec["pad"])
            loss = loss_sum(torch, logits, torch.tensor(labels, device=device, dtype=torch.long))
            observed = loss.detach().item()
            if not math.isfinite(observed):
                raise ValueError("nonfinite objective")
            total += observed
            (loss / count).backward()
            del loss, logits
        if any(param.grad is None for param in model.parameters()):
            raise ValueError("missing gradient")
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm, error_if_nonfinite=True)
        optim.step()
        optim.zero_grad(set_to_none=True)
        if not all(torch.isfinite(p).all().item() for p in model.parameters()):
            raise ValueError("nonfinite update")
        self._step += 1
        self._next_pin = None
        self._pending = False
        return {"update": self._step, "token_cursor": self._step * schedule["global_batch_tokens"],
                "batch_sha256": expected_batch_sha256, "loss": total / count, "targets": count,
                "gradient_norm": float(norm), "lr": rate, "spec_sha256": self._pin,
                "checkpoint_due": self._step in schedule["checkpoint_steps"],
                "evaluation_due": self._step in schedule["evaluation_steps"]}

    def run_to_checkpoint(self, sampler, *, expected_sampler_sha256, writer, observe, evaluate=None):
        """Drive exactly one scheduled interval. Discard live state on any failure."""
        _sha(expected_sampler_sha256)
        schedule = self._spec["schedule"]
        report = sampler.report
        identity = digest({
            "schema": "model-pretraining.dense-sampler/v1", "schedule": schedule,
            "config": self._spec["optimizer"], "dataset_sha256": self._spec["dataset"],
            "eos_id": self._spec["eos"], "pad_id": self._spec["pad"],
            "source_sha256": report["source_sha256"], "order_sha256": report["order_sha256"],
        })
        if (self._pending or self._step != sampler.completed_updates or self._step >= schedule["updates"]
                or self._step and (self._step not in schedule["checkpoint_steps"] or self._next_pin is None)
                or identity != report["identity_sha256"] or sampler.sampler_sha256 != expected_sampler_sha256):
            raise ValueError("unmatched update and sampler boundary")
        stop = next(step for step in schedule["checkpoint_steps"] if step > self._step)
        due = [step for step in schedule["evaluation_steps"] if self._step < step <= stop]
        if not callable(writer) or not callable(observe) or due and not callable(evaluate):
            raise ValueError("supply a checkpoint writer factory, observer and any scheduled evaluator")
        start = self._step
        targets = 0
        try:
            while self._step < stop:
                batch = sampler.peek()
                receipt = self.advance(batch.rows, expected_batch_sha256=batch.batch_sha256)
                if (receipt["update"] != batch.update or receipt["targets"] != batch.targets
                        or self._step != batch.update):
                    raise ValueError("optimizer receipt differs from selected batch")
                sampler.commit(update=receipt["update"], batch_sha256=receipt["batch_sha256"])
                targets += batch.targets
                if receipt["evaluation_due"]:
                    evaluation = evaluate(self._model, self._step)
                    _sha(evaluation)
                    receipt["evaluation_sha256"] = evaluation
                observe(receipt)
            state = sampler.checkpoint()
            pin = self.checkpoint(next_batch_sha256=state["next_batch_sha256"], sampler_sha256=digest(state),
                                  write=writer(dict(state)))
            _sha(pin)
        except BaseException:
            # The optimizer may already have advanced or a write may be ambiguous.
            self._pending = True
            raise
        return {"from_update": start, "update": stop, "targets": targets,
                "sampler_sha256": digest(state), "checkpoint_sha256": pin}

    def checkpoint(self, *, next_batch_sha256, sampler_sha256, write):
        """Synchronous exporter owns copying, integrity checks, atomic persistence and storage limits."""
        if self._pending or self._step not in self._spec["schedule"]["checkpoint_steps"]:
            raise ValueError("not a scheduled checkpoint boundary")
        _sha(next_batch_sha256)
        _sha(sampler_sha256)
        if self._next_pin is not None and self._next_pin != next_batch_sha256:
            raise ValueError("next batch changed at the same checkpoint")
        self._next_pin = next_batch_sha256
        record = {"schema": "model-pretraining.dense-boundary/v1", "spec_sha256": self._pin,
                  "update": self._step, "next_batch_sha256": next_batch_sha256,
                  "sampler_sha256": sampler_sha256}
        return write(record, self._model.state_dict(), self._optimizer.state_dict())

    def restore(self, record, weights, moments, *, sampler_sha256, next_batch_sha256):
        """Caller supplies verified tensors, a matching sampler and the next batch identity."""
        if self._pending or self._step:
            raise ValueError("restore requires a fresh adapter")
        _sha(next_batch_sha256)
        _sha(sampler_sha256)
        step = record["update"]
        if (type(step) is not int or step not in self._spec["schedule"]["checkpoint_steps"] or
                record != {"schema": "model-pretraining.dense-boundary/v1", "spec_sha256": self._pin,
                           "update": step, "next_batch_sha256": next_batch_sha256,
                           "sampler_sha256": sampler_sha256}):
            raise ValueError("incompatible restart")
        self._pending = True
        if (weights.keys() != self._model.state_dict().keys()
                or any(weights[name].shape != p.shape or weights[name].dtype != p.dtype
                       for name, p in self._model.named_parameters())):
            raise ValueError("export inventory or precision mismatch")
        expected = self._optimizer.state_dict()["param_groups"]
        expected[0]["lr"] = cosine_rate(self._config, step)
        if moments["param_groups"] != expected or set(moments["state"]) != set(expected[0]["params"]):
            raise ValueError("optimizer configuration or parameter order changed")
        self._model.load_state_dict(weights, strict=True)
        self._optimizer.load_state_dict(moments)
        for p in self._model.parameters():
            state = self._optimizer.state[p]
            if (state["step"].item() != step or state["exp_avg"].shape != p.shape
                    or state["exp_avg_sq"].shape != p.shape
                    or not all(self._torch.isfinite(t).all().item()
                               for t in (p, state["exp_avg"], state["exp_avg_sq"]))
                    or (state["exp_avg_sq"] < 0).any().item()):
                raise ValueError("inconsistent optimizer checkpoint")
        self._step = step
        self._next_pin = next_batch_sha256
        self._pending = False
