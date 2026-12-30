"""Offline CPU reference for explicitly masked, single-document responses."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import platform


FIXTURE = "b683c3be1887fac6f076072e69af9c33a43f3dac324ee204afdb24c39ac8cf7f"


def response_loss(*, tokens, response, logits, lengths, eos_id, pad_id, vocab_size):
    """Lengths count real tokens including EOS. The mask selects target tokens."""
    def valid_id(value):
        return type(value) is int and 0 <= value < vocab_size

    if type(vocab_size) is not int or not 2 <= vocab_size <= 65536 or not all(
            map(valid_id, (eos_id, pad_id))):
        raise ValueError("invalid vocabulary")
    if not all(type(v) is list and v for v in (tokens, response, logits, lengths)):
        raise ValueError("expected nonempty batches")
    if type(tokens[0]) is not list or not 2 <= len(tokens[0]) <= 2048:
        raise ValueError("invalid sequence width")
    width = len(tokens[0])
    targets, contributions, losses = [], [], []
    for ids, mask, scores, n in zip(tokens, response, logits, lengths, strict=True):
        if (not all(type(v) is list and len(v) == width for v in (ids, mask, scores))
                or type(n) is not int or not 2 <= n <= width):
            raise ValueError("inconsistent batch shape")
        if (not all(map(valid_id, ids)) or ids[n-1] != eos_id
                or set(ids[:n-1]).intersection((eos_id, pad_id)) or ids[n:] != [pad_id]*(width-n)):
            raise ValueError("expected one terminal EOS followed by padding")
        if any(type(m) is not bool for m in mask) or mask[0] or any(mask[n:]):
            raise ValueError("invalid response mask")
        labels = [None] * width
        terms = [0.0] * width
        for t, row in enumerate(scores):
            if (type(row) is not list or len(row) != vocab_size
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in row)):
                raise ValueError("invalid vocabulary logits")
            if t + 1 >= n or not mask[t+1]:
                continue
            labels[t] = target = ids[t+1]
            maximum = max(row)
            loss = (maximum - row[target]) + math.log(math.fsum(math.exp(v - maximum) for v in row))
            if not math.isfinite(loss):
                raise ValueError("nonfinite token loss")
            terms[t] = loss
            losses.append(loss)
        targets.append(labels)
        contributions.append(terms)
    if not losses:
        raise ValueError("no response targets")
    return dict(targets=targets, contributions=contributions, count=len(losses),
                mean_nll=math.fsum(losses) / len(losses))


def compare(observed, expected):
    """Check all coordinates including masked zeros, independently of the aggregate."""
    if observed["targets"] != expected["targets"] or observed["count"] != expected["count"]:
        raise ValueError("target or denominator mismatch")
    errors = [abs(observed["mean_nll"] - expected["mean_nll"])]
    for i, (actual, wanted) in enumerate(zip(observed["contributions"], expected["contributions"], strict=True)):
        for t, (a, b) in enumerate(zip(actual, wanted, strict=True)):
            if (a == 0) != (b == 0) or not abs(a-b) <= 1e-12:
                raise ValueError(f"contribution mismatch at [{i},{t}]")
            errors.append(abs(a-b))
    if not max(errors) <= 1e-12:
        raise ValueError("mean loss mismatch")
    return max(errors)


def verify(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != FIXTURE:
        raise ValueError("expected the pinned causal-response/v1 fixture")
    data = json.loads(raw)
    version = data.pop("version")
    expected = data.pop("expected")
    observed = response_loss(**data)
    return dict(observed, version=version, fixture_sha256=FIXTURE, python=platform.python_version(),
                dtype="float64", max_error=compare(observed, expected))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fixture", type=Path)
    args = cli.parse_args()
    try:
        print(json.dumps(verify(args.fixture), sort_keys=True, allow_nan=False))
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
