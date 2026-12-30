# Pretraining backlog

Last updated: 2026-12-26

The bounded [CPU replay candidate](../references/replay.md) has source evidence;
separate wheel/fresh-install acceptance also passed. The
[original mixed backlog](../provenance/pre-expansion/backlog.md) is historical.

- [x] Select one tiny architecture implementation from model-architectures, local runtime, complete authored tokenizer and portable export format for A01.
- [x] Consume frozen authored train/validation records without corpus downloads; general streaming loaders remain planned.
- [x] Implement callback-based optimization/scheduling and verify actual causal-model training and held-out loss in Lab.
- [x] Save complete training state and reject incompatible resume requests.
- [x] Prove checkpoint resume and generation on a bounded local source fixture.
- [x] Export weights/config/tokenizer references loadable by a trainer-free source consumer.
- [x] Accept the two local wheels in three isolated environments and load a trained export in the separately installed architecture consumer.
- [x] Add an opt-in [FP32 interval driver](../references/dense-step.md#run-one-checkpoint-interval) for the 300M schedules.
- [ ] Validate an actual full-size optimizer interval and restore with approved data and resources.
- [ ] Compare controlled data/model variants with recorded code, inputs, resources and failures.

SFT, preference losses, reward loops, and managed post-training adapters are
maintained by
[model-posttraining](https://github.com/alvarovillalbaa/model-posttraining).
