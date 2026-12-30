"""Sampling arithmetic and receipt replay. No graph, optimizer or training job."""

from dataclasses import replace
from itertools import chain, repeat
import unittest

from model_pretraining import RunConfig, digest
from model_pretraining.dense_sampler import DenseSampler
from model_pretraining.dense_step import prepare_batch
from model_pretraining.reference import MANIFEST_SHA256


def smoke():
    return {
        "schema": "model-pretraining.reference-schedule/v1", "recipe_sha256": "a" * 64,
        "model_manifest_sha256": MANIFEST_SHA256, "parameters": 300459008, "updates": 128,
        "global_batch_tokens": 8192, "sequence_length": 512, "tokens_target": 1048576,
        "checkpoint_steps": [64, 128], "evaluation_steps": [],
    }


def documents(widths=None):
    for i, size in enumerate(repeat(512, 2048) if widths is None else widths):
        yield f"doc-{i}", (8 + i,) + (65,) * (size - 2) + (3,)


def consume(sampler):
    batch = sampler.peek()
    sampler.commit(update=batch.update, batch_sha256=batch.batch_sha256)
    return batch


class SamplerChecks(unittest.TestCase):
    def setUp(self):
        self.config = RunConfig(batch_size=2, accumulation_steps=8, total_updates=128)
        self.options = dict(schedule=smoke(), config=self.config,
                            eos_id=3, pad_id=4, dataset_sha256="b" * 64)

    def test_exact_smoke_and_boundary_replay(self):
        sampler = DenseSampler(documents(), **self.options)
        seen, targets = set(), 0
        self.assertEqual(sampler.report["padding_tokens"], 0)
        self.assertEqual(sampler.report["selected_documents"], 2048)
        self.assertEqual(sampler.report["selected_tokens"], 1048576)
        for update in range(1, 129):
            batch = consume(sampler)
            self.assertEqual(batch.update, update)
            self.assertEqual(batch.batch_sha256, digest(batch.rows))
            self.assertEqual(len(batch.rows), 16)
            self.assertEqual(len(batch.document_ids), 16)
            for name, tokens in zip(batch.document_ids, batch.rows, strict=True):
                self.assertNotIn(name, seen)
                seen.add(name)
                self.assertEqual(tokens[0], int(name[4:]) + 8)
                self.assertEqual(tokens[-1], 3)
                self.assertEqual(len(tokens), 512)
            targets += batch.targets
            if update == 64:
                state = sampler.checkpoint()
                self.assertEqual(state["token_cursor"], 524288)
                self.assertEqual(state["document_cursor"], 1024)
                resumed = DenseSampler.restore(documents(), checkpoint=state,
                                               expected_sha256=sampler.sampler_sha256, **self.options)
                self.assertEqual(resumed.completed_updates, 64)
                self.assertEqual(resumed.next_batch_sha256, state["next_batch_sha256"])
            elif update > 64:
                self.assertEqual(consume(resumed), batch)
        self.assertEqual(len(seen), 2048)
        self.assertEqual(targets, 1046528)
        self.assertTrue(sampler.exhausted)
        self.assertEqual(sampler.sampler_sha256, resumed.sampler_sha256)
        self.assertEqual(sampler.checkpoint()["next_documents_sha256"], digest(()))
        done = DenseSampler.restore(documents(), checkpoint=sampler.checkpoint(),
                                    expected_sha256=sampler.sampler_sha256, **self.options)
        self.assertTrue(done.exhausted)
        with self.assertRaises(StopIteration):
            done.peek()

    def test_surplus_seed_and_receipt(self):
        widths = [512] * 2050
        sampler = DenseSampler(documents(widths), **self.options)
        self.assertEqual(sampler.report["surplus_documents"], 2)
        self.assertEqual(sampler.report["surplus_tokens"], 1024)
        first = sampler.peek()
        self.assertIs(sampler.peek(), first)
        for update, pin in ((True, first.batch_sha256), (2, first.batch_sha256), (1, "0" * 64)):
            with self.assertRaisesRegex(ValueError, "pending batch"):
                sampler.commit(update=update, batch_sha256=pin)
        self.assertEqual(sampler.completed_updates, 0)
        consume(sampler)
        with self.assertRaisesRegex(ValueError, "pending batch"):
            sampler.commit(update=1, batch_sha256=first.batch_sha256)
        other = DenseSampler(documents(widths), **{**self.options, "config": replace(self.config, sampler_seed=19)})
        self.assertNotEqual(first.document_ids, other.peek().document_ids)
        self.assertNotEqual(other.report["order_sha256"], sampler.report["order_sha256"])

    def test_padding_is_never_exposure_and_multiple_documents_share_a_row(self):
        widths = ([512] * 15 + [128] * 4) * 128
        config = replace(self.config, batch_size=17, accumulation_steps=1)
        sampler = DenseSampler(documents(widths), **{**self.options, "config": config})
        self.assertEqual(sampler.report["padding_tokens"], 128 * 512)
        self.assertEqual(sampler.report["selected_tokens"], sum(widths))
        batch = sampler.peek()
        self.assertEqual(len(batch.rows), 17)
        self.assertEqual(len(batch.document_ids), 19)
        self.assertEqual(sum(row.count(4) for row in batch.rows), 512)
        prepared, count = prepare_batch(batch.rows, smoke(), eos_id=3, pad_id=4)
        self.assertEqual(count, 8173)
        self.assertEqual(count, batch.targets)
        self.assertEqual(digest([row for row, _ in prepared]), batch.batch_sha256)

    def test_complementary_sizes_and_impossible_exact_fill(self):
        sampler = DenseSampler(documents([300] * 2048 + [212] * 2048), **self.options)
        self.assertEqual(sampler.report["selected_documents"], 4096)
        for row in sampler.peek().rows:
            self.assertEqual(row.count(3), 2)
            self.assertNotIn(4, row)
        with self.assertRaisesRegex(ValueError, "exact whole-document"):
            DenseSampler(documents([300] * 3500), **self.options)

    def test_bad_inventory_or_missing_exposure(self):
        for bad in ((65,), (3,), (65, 66), (3, 65, 3), (4, 3), (True, 3),
                    (65536, 3), (65,) * 512 + (3,), [65, 3]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                DenseSampler([("bad", bad)], **self.options)
        with self.assertRaisesRegex(ValueError, "distinct"):
            DenseSampler([("a", (65, 3)), ("a", (66, 3))], **self.options)
        with self.assertRaisesRegex(ValueError, "insufficient non-padding"):
            DenseSampler(documents(repeat(512, 2047)), **self.options)
        with self.assertRaisesRegex(ValueError, "insufficient complete"):
            DenseSampler(documents(), **{**self.options, "config": replace(self.config, batch_size=3)})

    def test_policy_identity_and_cursors_fail_closed(self):
        sampler = DenseSampler(documents(), **self.options)
        state = sampler.checkpoint()
        for key, changed in (("next_batch_sha256", "0" * 64), ("next_documents_sha256", "1" * 64),
                             ("document_cursor", 99), ("token_cursor", 1), ("update", True)):
            amended = {**state, key: changed}
            with self.subTest(key=key), self.assertRaises(ValueError):
                DenseSampler.restore(documents(), checkpoint=amended, expected_sha256=digest(amended),
                                     **self.options)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            DenseSampler.restore(documents(), checkpoint=state, expected_sha256="0" * 64, **self.options)
        for options in ({"dataset_sha256": "c" * 64}, {"config": replace(self.config, model_seed=42)},
                        {"schedule": dict(smoke(), recipe_sha256="f" * 64)}):
            with self.assertRaisesRegex(ValueError, "identity"):
                DenseSampler.restore(documents(), checkpoint=state, expected_sha256=digest(state),
                                     **{**self.options, **options})
        extra = (("extra", (9, 3)),)
        with self.assertRaisesRegex(ValueError, "identity"):
            DenseSampler.restore(chain(documents(), extra), checkpoint=state,
                                 expected_sha256=digest(state), **self.options)

    def test_invalid_schedule_and_pilot_preflight(self):
        for options in ({"schedule": dict(smoke(), checkpoint_steps=[64])},
                        {"schedule": dict(smoke(), global_batch_tokens=8192.)},
                        {"config": replace(self.config, batch_size=1)}, {"pad_id": 3}):
            with self.assertRaises(ValueError):
                DenseSampler((), **{**self.options, **options})
        pilot = dict(smoke(), updates=2048, global_batch_tokens=65536, sequence_length=2048,
                     tokens_target=134217728, checkpoint_steps=list(range(256, 2049, 256)),
                     evaluation_steps=list(range(128, 2049, 128)))
        config = replace(self.config, total_updates=2048, batch_size=4)
        with self.assertRaisesRegex(ValueError, "134217728 required"):
            DenseSampler((), **{**self.options, "schedule": pilot, "config": config})
