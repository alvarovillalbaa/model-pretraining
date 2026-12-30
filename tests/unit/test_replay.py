"""T2 authored objectives; no service, model download or production data."""

from dataclasses import replace
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from random import Random
import tempfile
import unittest
from unittest.mock import patch

from model_pretraining import (IndexedRecords, ObjectiveResult, RunConfig, Trainer, canonical,
                               inspect_checkpoint, learning_rate, write_new)


RECORDS = [{"id": f"row-{i}", "payload": {"target": float(i % 3 - 1)}} for i in range(7)]
CONTEXT = {"backend": "authored-quadratic/v1", "backend_package_sha256": "b" * 64,
           "model_config": {"parameters": 1}, "tokenizer": {"revision": "not-applicable/quadratic-v1", "sha256": "a" * 64}}


def objective(parameters, batch, rng):
    scale = 0.5 + rng.random()
    errors = [parameters[0] - row["payload"]["target"] for row in batch]
    return ObjectiveResult(scale * sum(error**2 for error in errors), len(errors),
                           (scale * sum(2 * error for error in errors),))


def trainer(config=RunConfig(), rows=RECORDS, callback=objective):
    return Trainer((0.25,), rows, callback, config=config, context=CONTEXT)


def restore(raw, config=RunConfig(), **changes):
    options = dict(expected_sha256=hashlib.sha256(raw).hexdigest(), initial_parameters=(0.25,),
                   records=RECORDS, objective=objective, config=config, context=CONTEXT)
    options.update(changes)
    return Trainer.restore(raw, **options)


EPOCH_SAMPLER = "epoch-seeded-shuffle/v1"


def epoch_reference(seed, epoch, count):
    label = f'["{EPOCH_SAMPLER}",{seed},{epoch}]'.encode()
    rng = Random(int(hashlib.sha256(label).hexdigest(), 16))
    order = list(range(count))
    rng.shuffle(order)
    version, words, gaussian = rng.getstate()
    return order, [version, list(words), gaussian]


class ReplayTests(unittest.TestCase):
    def test_clips_gradients_whose_squared_norm_or_scale_is_out_of_range(self):
        cases = (
            ((3e200, -4e200), 1.0, 5e200, (0.6, -0.8)),
            ((9e153, -1.2e154), 1.0, 1.5e154, (0.6, -0.8)),
            ((3e-200, -4e-200), 1e-200, 5e-200, (6e-201, -8e-201)),
            ((3e200, -4e200), 1e-110, 5e200, (6e-111, -8e-111)),
            ((3e200, -4e200), 1e-200, 5e200, (6e-201, -8e-201)),
        )
        for gradient, limit, expected_norm, clipped in cases:
            with self.subTest(gradient=gradient, limit=limit):
                config = RunConfig(batch_size=1, accumulation_steps=1, total_updates=1, warmup_updates=0,
                                   learning_rate=0.125, final_lr_ratio=1.0, clip_norm=limit,
                                   beta1=0.0, beta2=0.0, epsilon=0.125)
                run = Trainer((0.0, 0.0), RECORDS, lambda *_: ObjectiveResult(1.0, 1, gradient),
                              config=config, context=CONTEXT)
                update = run.step()
                self.assertTrue(math.isclose(update["gradient_norm"], expected_norm, rel_tol=1e-15))
                for index, expected in enumerate(clipped):
                    self.assertTrue(math.isclose(run.state["adam_m"][index], expected, rel_tol=1e-15))
                    expected_parameter = -0.125 * expected / (abs(expected) + 0.125)
                    self.assertTrue(math.isclose(run.parameters[index], expected_parameter, rel_tol=1e-15))

    def test_unrepresentable_gradient_norm_does_not_commit_the_step(self):
        config = RunConfig(accumulation_steps=1, total_updates=1, warmup_updates=0)
        run = Trainer((0.0, 0.0), RECORDS, lambda *_: ObjectiveResult(1.0, 1, (1.4e308, 1.4e308)),
                      config=config, context=CONTEXT)
        before = run.checkpoint_bytes()
        with self.assertRaisesRegex(ValueError, "gradient norm must be finite"):
            run.step()
        self.assertEqual(run.checkpoint_bytes(), before)

    def test_restore_rejects_known_mismatches_before_opening_indexed_data(self):
        raw = trainer().checkpoint_bytes()
        foreign = json.loads(raw)
        foreign["identity"]["runtime"]["platform"] = "authored-foreign-platform"
        for reader in ("read", "scan"):
            def unopened(*_):
                self.fail(f"restore invoked {reader} before checking the run identity")

            scan = unopened if reader == "scan" else None
            source = IndexedRecords(len(RECORDS), unopened, scan=scan)
            for label, checkpoint, changes in (
                    ("caller", raw, {"context": {**CONTEXT, "backend": "different/v1"}}),
                    ("tokenizer", raw, {"context": {**CONTEXT, "tokenizer": {
                        **CONTEXT["tokenizer"], "sha256": "c" * 64}}}),
                    ("config", raw, {"config": replace(RunConfig(), batch_size=3)}),
                    ("initial parameters", raw, {"initial_parameters": (0.5,)}),
                    ("declared count", raw, {"records": replace(source, count=len(RECORDS) + 1)}),
                    ("runtime", canonical(foreign) + b"\n", {})):
                with self.subTest(reader=reader, mismatch=label), self.assertRaisesRegex(ValueError, "identity mismatch"):
                    restore(checkpoint, **{"records": source, **changes})

    def test_restore_checks_rows_after_the_declared_identity_matches(self):
        run = trainer()
        run.advance(1)
        raw = run.checkpoint_bytes()
        checked = []
        changed = [{**RECORDS[0], "payload": {"target": 13}}, *RECORDS[1:]]

        def scan(visit):
            for index, row in enumerate(changed):
                checked.append(index)
                visit(index, row)

        source = IndexedRecords(len(RECORDS), lambda _: self.fail("expected one scan"), scan=scan)
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            restore(raw, records=source)
        self.assertEqual(checked, list(range(len(RECORDS))))

    def test_first_epoch_restore_checks_seeded_order_and_rng_before_reading_rows(self):
        config = RunConfig()
        run = trainer(config)
        alternate_rng = trainer(replace(config, sampler_seed=config.sampler_seed + 1)).state["sampler_rng"]
        reads = []

        def scan(visit):
            for index, row in enumerate(RECORDS):
                reads.append(index)
                visit(index, row)

        source = IndexedRecords(len(RECORDS), RECORDS.__getitem__, scan=scan)
        for advance in (0, 1, 3):  # Initial, pending, and end of the first epoch.
            run.advance(advance)
            raw = run.checkpoint_bytes()
            original = json.loads(raw)["state"]
            self.assertEqual(original["sampler_epoch"], 0)
            swapped = list(original["sampler_order"])
            swapped[-2], swapped[-1] = swapped[-1], swapped[-2]
            for field, alternate in (("sampler_order", swapped), ("sampler_rng", alternate_rng)):
                with self.subTest(micro_step=original["micro_step"], field=field):
                    body = json.loads(raw)
                    body["state"][field] = alternate
                    changed = canonical(body) + b"\n"
                    self.assertEqual(inspect_checkpoint(changed, expected_sha256=hashlib.sha256(changed).hexdigest()),
                                     body)
                    reads.clear()
                    with self.assertRaisesRegex(ValueError, "sampler state disagrees with the initial seed"):
                        restore(changed, config, records=source)
                    self.assertEqual(reads, [])
            reads.clear()
            self.assertEqual(restore(raw, config, records=source).checkpoint_bytes(), raw)
            self.assertEqual(reads, list(range(len(RECORDS))))

    def test_zero_progress_restore_checks_the_model_seed_before_reading_records(self):
        config = RunConfig()
        run = trainer(config)
        raw = run.checkpoint_bytes()
        alternate = trainer(replace(config, model_seed=config.model_seed + 1)).state["model_rng"]
        body = json.loads(raw)
        body["state"]["model_rng"] = alternate
        edited = canonical(body) + b"\n"
        self.assertEqual(inspect_checkpoint(edited, expected_sha256=hashlib.sha256(edited).hexdigest()), body)

        def unread(*_):
            self.fail("restore opened the dataset before checking the initial model RNG")

        with self.assertRaisesRegex(ValueError, "initial model RNG disagrees with the configured seed"):
            restore(edited, records=IndexedRecords(len(RECORDS), unread, scan=unread))
        self.assertEqual(restore(raw).step(), run.step())

    def test_independent_epoch_shuffles_match_reference_across_boundaries_and_resume(self):
        config = RunConfig(batch_size=3, accumulation_steps=2, warmup_updates=0, total_updates=8)
        options = dict(config=config, context=CONTEXT, sampler_rule=EPOCH_SAMPLER)
        run = Trainer((0.25,), RECORDS, objective, **options)
        start = json.loads(run.checkpoint_bytes())
        self.assertEqual(start["schema"], "training-checkpoint/v3")
        self.assertEqual(start["identity"]["sampler_rule"], EPOCH_SAMPLER)
        trace = run.advance(14)
        for epoch in range(4):
            order, rng = epoch_reference(config.sampler_seed, epoch, len(RECORDS))
            observed = [event for event in trace if event["sampler_epoch"] == epoch]
            self.assertEqual([row for event in observed for row in event["batch_ids"]],
                             [RECORDS[index]["id"] for index in order])
            self.assertEqual([event["sampler_cursor"] for event in observed], [3, 6, 7])
            self.assertTrue(all(event["sampler_rng_sha256"] == hashlib.sha256(canonical(rng)).hexdigest()
                                for event in observed))
        for cutoff in (0, 3, 4, 7, 13):
            with self.subTest(cutoff=cutoff):
                prefix = Trainer((0.25,), RECORDS, objective, **options)
                self.assertEqual(prefix.advance(cutoff), trace[:cutoff])
                resumed = restore(prefix.checkpoint_bytes(), config)
                self.assertEqual(resumed.advance(14 - cutoff), trace[cutoff:])
                self.assertEqual(resumed.checkpoint_bytes(), run.checkpoint_bytes())

    def test_epoch_restore_checks_later_permutation_and_rng_before_data_access(self):
        config = RunConfig(batch_size=1, accumulation_steps=3, warmup_updates=0, total_updates=9)
        run = Trainer((0.25,), RECORDS, objective, config=config, context=CONTEXT, sampler_rule=EPOCH_SAMPLER)
        run.advance(15)
        raw = run.checkpoint_bytes()
        body = json.loads(raw)
        self.assertEqual(body["state"]["sampler_epoch"], 2)
        permutation = body["state"]["sampler_order"][:]
        permutation[1], permutation[2] = permutation[2], permutation[1]
        reads = []

        def scan(visit):
            for index, row in enumerate(RECORDS):
                reads.append(index)
                visit(index, row)

        source = IndexedRecords(len(RECORDS), RECORDS.__getitem__, scan=scan)
        for field, value in (("sampler_order", permutation),
                             ("sampler_rng", epoch_reference(config.sampler_seed, 1, len(RECORDS))[1])):
            with self.subTest(field=field):
                edited = json.loads(raw)
                edited["state"][field] = value
                changed = canonical(edited) + b"\n"
                self.assertEqual(inspect_checkpoint(changed, expected_sha256=hashlib.sha256(changed).hexdigest()),
                                 edited)
                with self.assertRaisesRegex(ValueError, "sampler state disagrees with its epoch seed"):
                    restore(changed, config, records=source)
                self.assertEqual(reads, [])
        resumed = restore(raw, config, records=source)
        self.assertEqual(reads, list(range(len(RECORDS))))
        self.assertEqual(resumed.advance(3), run.advance(3))
        self.assertEqual(resumed.checkpoint_bytes(), run.checkpoint_bytes())

    def test_late_epoch_restore_only_needs_one_epoch_shuffle_and_initialization(self):
        # A valid boundary shape at the supported limit exercises restore cost
        # without training through millions of synthetic updates.
        count = len(RECORDS)
        config = RunConfig(batch_size=count, accumulation_steps=64, total_updates=100_000, warmup_updates=0)
        run = Trainer((0.25,), RECORDS, objective, config=config, context=CONTEXT, sampler_rule=EPOCH_SAMPLER)
        body = json.loads(run.checkpoint_bytes())
        steps = config.total_updates * config.accumulation_steps
        epoch = steps - 1
        order, rng = epoch_reference(config.sampler_seed, epoch, count)
        body["state"].update(micro_step=steps, sampler_epoch=epoch, sampler_cursor=count,
                             sampler_order=order, sampler_rng=rng, examples_seen=steps * count,
                             objective_weight_seen=steps * count, adam_step=config.total_updates,
                             schedule_step=config.total_updates)
        raw = canonical(body) + b"\n"
        with patch.object(Random, "shuffle", autospec=True, side_effect=Random.shuffle) as shuffle:
            resumed = restore(raw, config)
        self.assertEqual(shuffle.call_count, 2)
        self.assertEqual(resumed.checkpoint_bytes(), raw)

    def test_sampler_rule_is_required_for_v3_and_exclusive_to_it(self):
        with self.assertRaisesRegex(ValueError, "unknown sampler rule"):
            Trainer((0.25,), RECORDS, objective, config=RunConfig(), context=CONTEXT, sampler_rule="unknown")
        run = Trainer((0.25,), RECORDS, objective, config=RunConfig(), context=CONTEXT, sampler_rule=EPOCH_SAMPLER)
        original = json.loads(run.checkpoint_bytes())
        for version, rule in (("v3", None), ("v3", "unknown"), ("v2", EPOCH_SAMPLER), ("v1", EPOCH_SAMPLER)):
            with self.subTest(version=version, rule=rule):
                invalid = json.loads(canonical(original))
                invalid["schema"] = f"training-checkpoint/{version}"
                if rule is None:
                    del invalid["identity"]["sampler_rule"]
                else:
                    invalid["identity"]["sampler_rule"] = rule
                if version == "v1":
                    del invalid["identity"]["schedule_rule"]
                raw = canonical(invalid) + b"\n"
                with self.assertRaises(ValueError):
                    inspect_checkpoint(raw, expected_sha256=hashlib.sha256(raw).hexdigest())

    def test_model_gaussian_cache_survives_a_later_resume(self):
        def draw(parameters, batch, rng):
            value = rng.gauss(0, 1)
            return ObjectiveResult(value, len(batch), (value,))

        run = trainer(callback=draw)
        run.step()
        self.assertIsInstance(run.state["model_rng"][2], float)
        checkpoint = run.checkpoint_bytes()
        resumed = restore(checkpoint, objective=draw)
        self.assertEqual(resumed.advance(5), run.advance(5))
        self.assertEqual(resumed.checkpoint_bytes(), run.checkpoint_bytes())

    def test_objective_cannot_commit_a_degenerate_model_rng(self):
        def corrupt(parameters, batch, rng):
            rng.setstate((3, (0,) * 624 + (624,), None))
            return ObjectiveResult(1.0, 1, (1.0,))

        run = trainer(callback=corrupt)
        before = run.checkpoint_bytes()
        with self.assertRaisesRegex(ValueError, "all-zero generator state"):
            run.step()
        self.assertEqual(run.checkpoint_bytes(), before)

    def test_indexed_records_share_eager_identity_and_resume_pending_accumulation(self):
        rows = [{**row, "payload": {**row["payload"], "metadata": ("été", [True, 2])}} for row in RECORDS]
        calls = []

        def read(index):
            calls.append(index)
            return rows[index]

        config = RunConfig(batch_size=2, accumulation_steps=2, warmup_updates=0, total_updates=2)
        eager = trainer(config, rows)
        indexed = trainer(config, IndexedRecords(len(rows), read))
        self.assertEqual(calls, list(range(len(rows))))
        self.assertEqual(indexed.checkpoint_bytes(), eager.checkpoint_bytes())
        calls.clear()
        first, = indexed.advance(1)
        self.assertEqual(calls, [int(name.split("-")[-1]) for name in first["batch_ids"]])
        self.assertEqual(indexed.state["pending_microbatches"], 1)
        snapshot = indexed.checkpoint_bytes()
        resumed = restore(snapshot, config, records=rows)
        self.assertEqual([first] + resumed.advance(3), eager.advance(4))
        self.assertEqual(resumed.checkpoint_bytes(), eager.checkpoint_bytes())

    def test_trace_keeps_verified_ids_when_an_objective_edits_its_batch_copy(self):
        config = RunConfig(batch_size=3, accumulation_steps=2, warmup_updates=0, total_updates=2)
        reference = trainer(config)
        expected = reference.advance(4)
        source_bytes = canonical(RECORDS)

        for mutation in ("rename", "remove"):
            def scratch_work(parameters, batch, rng):
                result = objective(parameters, batch, rng)
                for row in batch:
                    if mutation == "rename":
                        row["id"] = "objective workspace name"
                    else:
                        row.pop("id")
                    row["payload"].clear()
                return result

            for mode, records in (
                    ("eager", RECORDS),
                    ("indexed", IndexedRecords(len(RECORDS), RECORDS.__getitem__)),
                    ("indexed batch", IndexedRecords(len(RECORDS), RECORDS.__getitem__,
                                                     read_batch=lambda indices: [RECORDS[i] for i in indices]))):
                with self.subTest(mutation=mutation, mode=mode):
                    run = trainer(config, records, scratch_work)
                    prefix = run.advance(1)
                    self.assertEqual(run.state["pending_microbatches"], 1)
                    resumed = restore(run.checkpoint_bytes(), config, records=records, objective=scratch_work)
                    self.assertEqual(prefix + resumed.advance(3), expected)
                    self.assertEqual(resumed.checkpoint_bytes(), reference.checkpoint_bytes())
        self.assertEqual(canonical(RECORDS), source_bytes)

    def test_indexed_failure_never_advances_state_or_invokes_objective(self):
        rows = json.loads(canonical(RECORDS))
        objective_calls = []

        def counted(parameters, batch, rng):
            objective_calls.append(tuple(row["id"] for row in batch))
            return objective(parameters, batch, rng)

        indexed = trainer(rows=IndexedRecords(len(rows), rows.__getitem__), callback=counted)
        state = indexed.checkpoint_bytes()
        position = indexed.state["sampler_order"][1]
        record = rows[position]
        rows[position] = {**record, "payload": {"target": 90}}
        with self.assertRaisesRegex(ValueError, "differs from the verified dataset"):
            indexed.step()
        self.assertEqual(indexed.checkpoint_bytes(), state)
        self.assertEqual(objective_calls, [])
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            restore(state, records=IndexedRecords(len(rows), rows.__getitem__))
        rows[position] = record
        self.assertEqual(indexed.step(), trainer().step())

    def test_indexed_source_obeys_eager_record_count_identity_and_byte_limits(self):
        for source, reason in (
                (IndexedRecords(0, lambda _: self.fail("unexpected fetch")), "record count"),
                (IndexedRecords(2, lambda _: RECORDS[0]), "IDs must be unique"),
                (IndexedRecords(1, lambda _: {"id": "a", "payload": "x" * (1024**2)}), "exceed 1 MiB"),
                (IndexedRecords(1, lambda _: {"id": "a"}), "opaque payload")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                trainer(rows=source)

    def test_batch_source_verifies_rows_in_order_then_reads_each_sample_once(self):
        prefetched = []
        requests = []

        def single(index):
            prefetched.append(index)
            return RECORDS[index]

        def batch(positions):
            self.assertIs(type(positions), tuple)
            requests.append(positions)
            return [RECORDS[index] for index in positions]

        config = RunConfig(batch_size=3, accumulation_steps=2, warmup_updates=0, total_updates=2)
        source = IndexedRecords(len(RECORDS), single, read_batch=batch)
        run = trainer(config, source)
        self.assertEqual(prefetched, list(range(len(RECORDS))))
        prefix = run.advance(1)
        self.assertEqual(run.state["pending_microbatches"], 1)
        resumed = restore(run.checkpoint_bytes(), config, records=source)
        actual = prefix + resumed.advance(3)
        expected = trainer(config)
        self.assertEqual(actual, expected.advance(4))
        self.assertEqual(resumed.checkpoint_bytes(), expected.checkpoint_bytes())
        self.assertEqual(prefetched, list(range(len(RECORDS))) * 2)
        self.assertEqual(requests, [tuple(int(name[4:]) for name in step["batch_ids"]) for step in actual])
        self.assertEqual([len(batch) for batch in requests], [3, 3, 1, 3])

    def test_bad_batch_results_leave_sampler_and_optimizer_state_unchanged(self):
        rows = json.loads(canonical(RECORDS))
        requested = []
        objective_calls = []
        fault = None

        def batch(indices):
            requested.append(indices)
            selected = [rows[index] for index in indices]
            if fault == "short":
                return selected[:1]
            if fault == "reordered":
                return selected[::-1]
            if fault == "corrupt":
                selected[-1] = {**selected[-1], "payload": {"target": 901}}
            if fault == "io":
                raise OSError("authored read failure")
            return tuple(selected)

        def counted(parameters, records, rng):
            objective_calls.append(True)
            return objective(parameters, records, rng)

        source = IndexedRecords(len(rows), rows.__getitem__, read_batch=batch)
        run = trainer(rows=source, callback=counted)
        before = run.checkpoint_bytes()
        for fault, error, reason in (("short", ValueError, "one record per sampled position"),
                                     ("reordered", ValueError, "differs from the verified dataset"),
                                     ("corrupt", ValueError, "differs from the verified dataset"),
                                     ("io", OSError, "authored read failure")):
            with self.subTest(fault=fault), self.assertRaisesRegex(error, reason):
                run.step()
            self.assertEqual(run.checkpoint_bytes(), before)
            self.assertEqual(objective_calls, [])
        fault = None
        self.assertEqual(run.step(), trainer().step())
        self.assertTrue(all(positions == requested[0] for positions in requested))
        self.assertEqual(objective_calls, [True])

    def test_scan_preserves_dataset_and_checkpoint_when_rebuilt_on_restore(self):
        scanned = []
        fetched = []

        def scan(visit):
            scanned.append(True)
            for index, row in enumerate(RECORDS):
                visit(index, row)

        def read(index):
            fetched.append(index)
            return RECORDS[index]

        config = RunConfig(batch_size=3, accumulation_steps=2, warmup_updates=0, total_updates=2)
        source = IndexedRecords(len(RECORDS), read, scan=scan)
        reference = trainer(config)
        run = trainer(config, source)
        self.assertEqual(run.checkpoint_bytes(), reference.checkpoint_bytes())
        self.assertEqual(scanned, [True])
        self.assertFalse(fetched)
        prefix = run.advance(1)
        snapshot = run.checkpoint_bytes()
        count = len(fetched)
        resumed = restore(snapshot, config, records=source)
        self.assertEqual(scanned, [True, True])
        self.assertEqual(len(fetched), count)
        self.assertEqual(prefix + resumed.advance(3), reference.advance(4))
        self.assertEqual(resumed.checkpoint_bytes(), reference.checkpoint_bytes())

    def test_scan_rejects_incomplete_out_of_order_or_excess_rows(self):
        for indices, message in (((0,), "did not visit all"), ((1, 0), "each position in order"),
                                 ((0, 0), "each position in order"), ((0, 1, 2), "each position in order")):
            def scan(visit):
                for position in indices:
                    visit(position, RECORDS[position])

            source = IndexedRecords(2, lambda _: self.fail("unexpected point read during scan"), scan=scan)
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, message):
                trainer(rows=source)

    def test_adam_first_update_matches_hand_moments_and_bias_correction(self):
        config = RunConfig(batch_size=1, accumulation_steps=1, learning_rate=0.1,
                           beta1=0.5, beta2=0.5, clip_norm=100, warmup_updates=0,
                           total_updates=2, final_lr_ratio=1)
        fixed = lambda p, batch, rng: ObjectiveResult((p[0] - 1)**2, 1, (2 * (p[0] - 1),))
        run = Trainer((0.0,), RECORDS[:1], fixed, config=config, context=CONTEXT)
        trace = run.step()
        self.assertEqual(run.state["adam_m"], [-1.0])
        self.assertEqual(run.state["adam_v"], [2.0])
        self.assertAlmostEqual(run.parameters[0], 0.1 * 2 / (2 + 1e-8), places=15)
        self.assertEqual(trace["optimizer_step"], 1)

    def test_adam_adaptive_change_survives_an_underflowing_or_subnormal_numerator(self):
        gradient = math.ldexp(1.0, -500)
        quantum = math.ulp(0.0)
        for rate in (math.ldexp(1.0, -600), math.ldexp(1.5, -574), quantum, 3 * quantum, 4 * quantum):
            with self.subTest(rate=rate):
                config = RunConfig(batch_size=1, accumulation_steps=1, learning_rate=rate,
                                   beta1=0.5, beta2=0.5, epsilon=gradient, clip_norm=1,
                                   warmup_updates=0, total_updates=1, final_lr_ratio=1)
                run = Trainer((0.0, 0.0, 0.25), RECORDS[:1],
                              lambda *_: ObjectiveResult(1.0, 1, (gradient, -gradient, 0.0)),
                              config=config, context=CONTEXT)
                trace = run.step()
                self.assertEqual(trace["learning_rate"], rate)
                self.assertEqual(run.state["adam_m"], [gradient / 2, -gradient / 2, 0.0])
                self.assertEqual(run.state["adam_v"], [gradient**2 / 2] * 2 + [0.0])
                # Bias correction gives |g| and g²; epsilon equals |g|.
                expected_change = float(Fraction(rate) / 2)
                self.assertEqual(run.parameters, (-expected_change, expected_change, 0.25))

    def test_adam_rounds_the_full_adaptive_change_when_reordering_would_also_lose_it(self):
        gradient = math.ulp(0.0)
        config = RunConfig(batch_size=1, accumulation_steps=1, learning_rate=0.5,
                           beta1=0, beta2=0, epsilon=0.75, warmup_updates=0,
                           total_updates=1, final_lr_ratio=1)
        run = Trainer((0.0,), RECORDS[:1], lambda *_: ObjectiveResult(1.0, 1, (gradient,)),
                      config=config, context=CONTEXT)
        run.step()
        self.assertEqual(run.state["adam_m"], [gradient])
        self.assertEqual(run.state["adam_v"], [0.0])
        # Two thirds of the smallest subnormal rounds to that subnormal.
        self.assertEqual(run.parameters, (-gradient,))

    def test_warmup_and_decay_reference_values(self):
        config = RunConfig(learning_rate=1.0, warmup_updates=2, total_updates=6, final_lr_ratio=0.2)
        self.assertEqual([learning_rate(config, i) for i in range(1, 4)], [0.5, 1.0, 0.8])
        self.assertEqual(learning_rate(config, 6), 0.2)

    def test_schedule_rounds_once_across_warmup_and_decay(self):
        subnormal = math.ulp(0.0)
        cases = ((0.02, 0.1, 2, 24), (0.5, 1e-20, 1, 2), (0.1, 0, 3, 9),
                 (1, 1, 0, 4), (0.5, 1e-20, 0, 1),
                 (subnormal, 0.75, 2, 5), (subnormal, 0.5, 0, 1))
        for base, ratio, warmup, total in cases:
            with self.subTest(base=base, ratio=ratio, warmup=warmup, total=total):
                config = RunConfig(learning_rate=base, final_lr_ratio=ratio,
                                   warmup_updates=warmup, total_updates=total)
                peak = Fraction(base)
                endpoint = peak * Fraction(ratio)
                expected = []
                for update in range(1, total + 1):
                    if update <= warmup:
                        value = Fraction(update, warmup) * peak
                    else:
                        t = Fraction(update - warmup, total - warmup)
                        value = (1 - t) * peak + t * endpoint
                    expected.append(float(value))
                actual = [learning_rate(config, update) for update in range(1, total + 1)]
                self.assertEqual(actual, expected)
                self.assertEqual(actual[-1], base * ratio)

    def test_terminal_optimizer_update_preserves_the_checkpoint_schedule(self):
        config = RunConfig(batch_size=1, accumulation_steps=2, learning_rate=1.0,
                           beta1=0, beta2=0, epsilon=1, warmup_updates=1, total_updates=2,
                           final_lr_ratio=1e-20)

        def linear(parameters, _batch, _rng):
            return ObjectiveResult(1 + parameters[0], 1, (1.0,))

        kwargs = dict(initial_parameters=(0.5,), records=RECORDS, config=config,
                      objective=linear, context=CONTEXT)
        run = Trainer(**kwargs)
        run.advance(3)
        self.assertEqual(run.parameters, (0.0,))
        raw = run.checkpoint_bytes()
        body = inspect_checkpoint(raw, expected_sha256=hashlib.sha256(raw).hexdigest())
        self.assertEqual(body["schema"], "training-checkpoint/v2")
        resumed = restore(raw, **kwargs)
        final_step = resumed.step()
        self.assertEqual(final_step, run.step())
        self.assertEqual(final_step["learning_rate"], 1e-20)
        self.assertEqual(resumed.parameters, (-5e-21,))
        self.assertEqual(resumed.checkpoint_bytes(), run.checkpoint_bytes())

        # The single warmup update has identical state under both formulas.
        body["schema"] = "training-checkpoint/v1"
        del body["identity"]["schedule_rule"]
        legacy_raw = canonical(body) + b"\n"
        legacy = restore(legacy_raw, **kwargs)
        self.assertEqual(legacy.checkpoint_bytes(), legacy_raw)
        self.assertNotEqual(legacy.identity_sha256, resumed.identity_sha256)
        self.assertEqual(legacy.step()["learning_rate"], 0.0)
        self.assertEqual(legacy.parameters, (0.0,))
        self.assertEqual(json.loads(legacy.checkpoint_bytes())["schema"], "training-checkpoint/v1")

    def test_resume_exactly_matches_all_subsequent_events_and_state(self):
        for seed in (3, 17, 29):
            config = RunConfig(sampler_seed=seed, model_seed=seed + 1)
            uninterrupted = trainer(config)
            reference = uninterrupted.advance(16)
            for cut in (0, 1, 2, 3, 4, 7, 8, 15, 16):
                with self.subTest(seed=seed, cut=cut):
                    prefix = trainer(config)
                    events = prefix.advance(cut)
                    resumed = restore(prefix.checkpoint_bytes(), config)
                    self.assertEqual(events + resumed.advance(16 - cut), reference)
                    self.assertEqual(resumed.checkpoint_bytes(), uninterrupted.checkpoint_bytes())

    def test_weighted_accumulation_matches_one_combined_batch(self):
        rows = [{"id": "a", "payload": {"target": -1, "weight": 1}},
                {"id": "b", "payload": {"target": 1, "weight": 3}}]
        def weighted(p, batch, rng):
            loss = sum(row["payload"]["weight"] * (p[0] - row["payload"]["target"])**2 for row in batch)
            grad = sum(2 * row["payload"]["weight"] * (p[0] - row["payload"]["target"]) for row in batch)
            return ObjectiveResult(loss, sum(row["payload"]["weight"] for row in batch), (grad,))
        config = RunConfig(batch_size=2, accumulation_steps=1, beta1=0.5, beta2=0.5)
        large = Trainer((0.0,), rows, weighted, config=config, context=CONTEXT)
        small = Trainer((0.0,), rows, weighted, config=replace(config, batch_size=1, accumulation_steps=2), context=CONTEXT)
        large.step(); small.advance(2)
        self.assertEqual(large.parameters, small.parameters)
        self.assertEqual(large.state["adam_m"], [-0.5])

    def test_snapshot_binds_data_model_tokenizer_config_and_initial_weights(self):
        run = trainer(); run.advance(3); raw = run.checkpoint_bytes()
        changed = json.loads(json.dumps(RECORDS)); changed[0]["payload"]["target"] = 5
        for changes in ({"records": changed}, {"initial_parameters": (0.5,)},
                        {"context": dict(CONTEXT, backend="other/v1")},
                        {"context": dict(CONTEXT, tokenizer={"revision": "changed", "sha256": "a" * 64})},
                        {"config": replace(RunConfig(), learning_rate=0.03)},
                        {"expected_sha256": "0" * 64}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                restore(raw, **changes)

    def test_invalid_objective_cannot_partially_advance_any_owned_state(self):
        def bad(parameters, batch, rng):
            rng.random(); batch[0]["payload"]["target"] = 100
            return ObjectiveResult(1.0, 1, (float("nan"),))
        run = trainer(callback=bad); before = run.checkpoint_bytes()
        with self.assertRaises(ValueError): run.step()
        self.assertEqual(run.checkpoint_bytes(), before)
        self.assertEqual(RECORDS[0]["payload"]["target"], -1.0)

    def test_checkpoint_is_a_detached_copy_and_sampler_coverage_is_complete(self):
        run = trainer(); detached = run.state; detached["parameters"][0] = 200
        self.assertEqual(run.parameters, (0.25,))
        events = run.advance(4)
        self.assertEqual(sorted(item for event in events for item in event["batch_ids"]), sorted(row["id"] for row in RECORDS))
        self.assertEqual([len(event["batch_ids"]) for event in events], [2, 2, 2, 1])

    def test_atomic_exclusive_publication_preserves_existing_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"; raw = trainer().checkpoint_bytes()
            self.assertEqual(write_new(path, raw), hashlib.sha256(raw).hexdigest())
            with self.assertRaises(FileExistsError): write_new(path, b"replace")
            self.assertEqual(path.read_bytes(), raw)
            self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["state.json"])

    def test_export_passes_only_parameters_and_explicit_lineage_to_backend(self):
        run = trainer(); run.advance(2)
        def serializer(parameters, identity, checkpoint):
            self.assertEqual(parameters, run.parameters)
            self.assertEqual(identity, run.identity_sha256)
            self.assertEqual(checkpoint, hashlib.sha256(run.checkpoint_bytes()).hexdigest())
            return b"authored backend format"
        self.assertEqual(run.export(serializer), b"authored backend format")

    def test_budget_and_native_input_domains_fail_before_training(self):
        for config in (RunConfig(batch_size=True), RunConfig(epsilon=0), RunConfig(beta2=1),
                       RunConfig(model_seed=-1), RunConfig(warmup_updates=24)):
            with self.subTest(config=config), self.assertRaises(ValueError): trainer(config)
        with self.assertRaises(ValueError): trainer(rows=RECORDS + [RECORDS[0]])
        with self.assertRaises(ValueError): canonical({1: "ambiguous key"})
        with self.assertRaises(ValueError): Trainer((0.0,), RECORDS, objective, config=RunConfig(), context={})
        run = trainer(RunConfig(total_updates=1, warmup_updates=0)); run.advance(2)
        with self.assertRaises(ValueError): run.step()


if __name__ == "__main__": unittest.main()
