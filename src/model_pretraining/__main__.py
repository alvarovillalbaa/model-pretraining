"""Inspect a complete local training checkpoint without loading model code."""

import argparse
import json
from pathlib import Path

from .replay import MAX_CHECKPOINT_BYTES, digest, inspect_checkpoint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.checkpoint.open("rb") as handle:
            raw = handle.read(MAX_CHECKPOINT_BYTES + 1)
        body = inspect_checkpoint(raw, expected_sha256=args.sha256)
        print(json.dumps({"schema": "training-checkpoint-inspection/v1", "checkpoint_sha256": args.sha256,
            "identity_sha256": digest(body["identity"]), "micro_step": body["state"]["micro_step"],
            "optimizer_step": body["state"]["adam_step"], "structurally_valid": True,
            "compatible_restore_checked": False}, sort_keys=True))
        return 0
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
