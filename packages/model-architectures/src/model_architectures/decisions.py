"""Typed, independent question readout and analytic controls for decision research."""

from copy import deepcopy
from hashlib import sha256
import json
import math
import re
from time import perf_counter_ns


def _bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _identifier(value):
    if type(value) is not str or not re.fullmatch(r"[a-zA-Z0-9._:/-]{1,128}", value):
        raise ValueError("expected an opaque identifier")
    return value


def _number(value):
    if type(value) not in (int, float) or abs(value) > 1e100 or not math.isfinite(value):
        raise ValueError("finite numeric value required")
    return value


def _objects(rows, minimum, maximum, fields):
    if type(rows) is not list or not minimum <= len(rows) <= maximum:
        raise ValueError("collection outside request bounds")
    seen = set()
    for row in rows:
        if type(row) is not dict or set(row) != fields or _identifier(row["id"]) in seen:
            raise ValueError("invalid or duplicate item")
        if type(row["text"]) is not str or not row["text"].strip() or len(row["text"].encode()) > 32768:
            raise ValueError("nonempty bounded text required")
        seen.add(row["id"])
    return seen


def validate_request(request):
    if (type(request) is not dict
            or set(request) != {"schema", "request_id", "dictionary_id", "spans", "questions"}
            or request["schema"] != "decision-request/v1"):
        raise ValueError("invalid decision request")
    _identifier(request["request_id"])
    _identifier(request["dictionary_id"])
    _objects(request["spans"], 0, 256, {"id", "text"})
    _objects(request["questions"], 1, 32, {"id", "text", "options"})
    for question in request["questions"]:
        options = question["options"]
        _objects(options, 2, 16, {"id", "text"})
        if len({" ".join(o["text"].casefold().split()) for o in options}) != len(options):
            raise ValueError("ambiguous duplicate option text")
    if len(_bytes(request)) > 262144:
        raise ValueError("request exceeds canonical byte limit")


def _evidence(ids, visible):
    if (type(ids) is not list or any(type(i) is not str or i not in visible for i in ids)
            or len(ids) != len(set(ids))):
        raise ValueError("evidence must be distinct visible spans")


def validate_response(request, response):
    validate_request(request)
    if (type(response) is not dict or set(response) != {"schema", "request_id", "dictionary_id", "answers"}
            or response["schema"] != "decision-response/v1"
            or any(response[k] != request[k] for k in ("request_id", "dictionary_id"))
            or type(response["answers"]) is not list or len(response["answers"]) != len(request["questions"])):
        raise ValueError("mismatched decision envelope")
    for q, row in zip(request["questions"], response["answers"]):
        ids = [option["id"] for option in q["options"]]
        if (type(row) is not dict or set(row) != {"question_id", "option_ids", "probabilities",
                                                  "chosen", "abstained", "evidence", "refined"}
                or row["question_id"] != q["id"] or row["option_ids"] != ids
                or type(row["refined"]) is not bool or type(row["abstained"]) is not bool):
            raise ValueError("invalid decision fields or ordering")
        values = row["probabilities"]
        if (type(values) is not list or len(values) != len(ids)
                or any(not 0 <= _number(v) <= 1 for v in values)
                or abs(math.fsum(values) - 1) > 1e-12):
            raise ValueError("closed normalized distribution required")
        best = min(i for i, p in zip(ids, values) if p == max(values))
        if row["chosen"] != (None if row["abstained"] else best):
            raise ValueError("choose a maximum probability option or explicitly abstain")
        _evidence(row["evidence"], {s["id"] for s in request["spans"]})


def _read(callback, spans, q, ids):
    estimate = callback(deepcopy(spans), deepcopy(q))
    if (type(estimate) is not dict or set(estimate) != {"logits", "evidence", "predicted_gain"}
            or type(estimate["logits"]) is not dict or set(estimate["logits"]) != set(ids)):
        raise ValueError("readout must cover exactly the current option IDs")
    _evidence(estimate["evidence"], {s["id"] for s in spans})
    logits = [_number(estimate["logits"][i]) for i in ids]
    top = max(logits)
    masses = [math.exp(score - top) for score in logits]
    z = math.fsum(masses)
    return [p / z for p in masses], estimate["evidence"], _number(estimate["predicted_gain"])


def signed_gain(first_probability, refined_probability, *, split, fold, fitted_folds):
    """Signed reduction in log loss on one held-out training fold's true option."""
    if (split != "train" or type(fitted_folds) not in (list, tuple) or not fitted_folds
            or _identifier(fold) in {_identifier(f) for f in fitted_folds}):
        raise ValueError("out-of-fold training observations required")
    if not all(0 < _number(p) <= 1 for p in (first_probability, refined_probability)):
        raise ValueError("gold probabilities must be in (0, 1]")
    return math.log(refined_probability) - math.log(first_probability)


def split_manifest(cases):
    """Freeze caller-assigned provenance groups before any paraphrase generation."""
    partitions = {key: [] for key in ("train", "calibration", "development", "confirmation", "replication")}
    fields = ("state_id", "lineage_id", "template_id", "source_id")
    seen = set()
    owners = {}
    for row in cases:
        if (type(row) is not dict or set(row) != {"case_id", "split", *fields}
                or _identifier(row["case_id"]) in seen or _identifier(row["split"]) not in partitions):
            raise ValueError("invalid or duplicate case assignment")
        seen.add(row["case_id"])
        for field in fields:
            group = field, _identifier(row[field])
            if owners.setdefault(group, row["split"]) != row["split"]:
                raise ValueError("provenance group crosses splits")
        partitions[row["split"]].append(dict(row))
    if not all(partitions.values()):
        raise ValueError("all five partitions require a case")
    for rows in partitions.values():
        rows.sort(key=lambda row: row["case_id"])
    return {"schema": "model-architectures.decision-splits/v1", "partitions": partitions,
            "split_ids": {k: sha256(_bytes(rows)).hexdigest() for k, rows in partitions.items()}}


def decide(request, *, first_pass, refine=None, policy="never", span_cap=1, penalty=0.0,
           abstain_below=0.0, threshold=0.5, seed=0, timings=None):
    """Evaluate one question at a time without exposing other questions or labels."""
    validate_request(request)
    if (policy not in ("never", "always", "gain", "uncertainty", "random", "fixed")
            or type(span_cap) is not int or not 1 <= span_cap <= 256
            or not 0 <= _number(abstain_below) <= 1 or _number(penalty) < 0
            or not 0 <= _number(threshold) <= 1 or type(seed) is not int or not 0 <= seed < 2**63
            or not callable(first_pass) or (policy != "never" and not callable(refine))):
        raise ValueError("invalid decision policy or missing readout")
    answers = []
    initial_ns = refinement_ns = 0
    spans = request["spans"]
    lookup = {s["id"]: s for s in spans}
    for question in request["questions"]:
        start = perf_counter_ns()
        ids = [o["id"] for o in question["options"]]
        q = dict(question, options=sorted(question["options"], key=lambda o: o["id"]))
        probs, evidence, gain = _read(first_pass, spans, q, ids)
        if policy == "random":
            draw = sha256(_bytes([seed, request["request_id"], q["id"]])).digest()
            rerun = int.from_bytes(draw[:8], "big") < threshold * 2**64
        elif policy == "uncertainty":
            rerun = 1 - max(probs) >= threshold
        elif policy == "gain":
            rerun = gain > penalty
        else:
            rerun = policy in ("always", "fixed")
        selected = spans[:span_cap] if policy == "fixed" else [lookup[i] for i in evidence[:span_cap]]
        refined = bool(rerun and selected)
        initial_ns += perf_counter_ns() - start
        if refined:
            start = perf_counter_ns()
            probs, evidence, _ = _read(refine, selected, q, ids)
            refinement_ns += perf_counter_ns() - start
        best = max(probs)
        abstained = best < abstain_below
        answers.append({"question_id": q["id"], "option_ids": ids, "probabilities": probs,
                        "chosen": None if abstained else min(i for i, p in zip(ids, probs) if p == best),
                        "abstained": abstained, "evidence": evidence, "refined": refined})
    result = {"schema": "decision-response/v1", "request_id": request["request_id"],
              "dictionary_id": request["dictionary_id"], "answers": answers}
    validate_response(request, result)
    if timings is not None:
        timings.update(initial_read=initial_ns, refinement=refinement_ns)
    return result


_DICTIONARY = "duration-change/v1"
_LABELS = ["increase", "decrease", "same", "unknown"]
_QUESTION = "How did the duration in days change?"


def revision_case(request_id, *, before, after):
    """Generate an authored duration comparison with optional missing evidence."""
    spans = []
    for key, value in (("before", before), ("after", after)):
        if value is not None:
            if type(value) is not int or not 0 <= value <= 10**9:
                raise ValueError("nonnegative integral days or missing value required")
            spans.append({"id": key, "text": str(value)})
    result = {"schema": "decision-request/v1", "request_id": _identifier(request_id),
              "dictionary_id": _DICTIONARY, "spans": spans,
              "questions": [{"id": "duration", "text": _QUESTION,
                             "options": [{"id": label, "text": label} for label in _LABELS]}]}
    return result


def rule_artifact():
    return _bytes({"schema": "decision-artifact/v1", "architecture": "duration-rule/v1",
                   "dictionary_id": _DICTIONARY, "options": _LABELS,
                   "question": _QUESTION, "precision": "float64", "truncation": "reject",
                   "routing": "never", "chosen_logit": 4.0, "other_logit": 0.0})


def _duration(spans, q):
    if (q["text"] != _QUESTION or sorted(o["id"] for o in q["options"]) != sorted(_LABELS)
            or any(o["text"] != o["id"] for o in q["options"])):
        raise ValueError("unsupported duration dictionary")
    days = {}
    for span in spans:
        if (span["id"] not in ("before", "after") or not re.fullmatch(r"0|[1-9][0-9]{0,9}", span["text"])
                or int(span["text"]) > 10**9):
            raise ValueError("invalid duration span")
        days[span["id"]] = int(span["text"])
    answer = "unknown"
    if len(days) == 2:
        delta = days["after"] - days["before"]
        answer = "increase" if delta > 0 else "decrease" if delta < 0 else "same"
    return {"logits": {i: 4.0 if i == answer else 0.0 for i in _LABELS},
            "evidence": sorted(days), "predicted_gain": 0.0}


def load(raw):
    """Create the deterministic numeric baseline only, refusing all other artifacts."""
    if type(raw) is not bytes or raw != rule_artifact():
        raise ValueError("unsupported rule artifact")

    def run(request, timings):
        if request["dictionary_id"] != _DICTIONARY:
            raise ValueError("dictionary mismatch")
        return decide(request, first_pass=_duration, timings=timings)

    return run
