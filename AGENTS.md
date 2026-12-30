# model-pretraining agent instructions

- Read README.md and docs/specs/README.md before changing behavior.
- This repository owns its component. Never import lab or assume sibling checkouts.
- Preserve user work, source history, and extraction provenance.
- The local A01 candidate implements a callback-based CPU optimizer, sampler and complete checkpoint resume. Keep this bounded implementation distinct from planned scaled adapters and from installed-package or release acceptance.
- Declare dependencies explicitly. Do not install GPU stacks or contact providers implicitly.
- Keep datasets, weights, credentials, caches, and large run artifacts outside Git.
- Run focused checks for changed behavior and git diff --check; retain proof limits.
