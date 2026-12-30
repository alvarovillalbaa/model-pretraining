"""Inspect explicit portable weights and run a bounded greedy CPU example."""

import argparse
import json
from pathlib import Path

from .portable import MAX_MODEL_BYTES, generate, load_model, model_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--tokenizer-sha256", required=True)
    parser.add_argument("--tokenizer-revision", required=True)
    parser.add_argument("--prompt", default="[0]", help="JSON array of token IDs, without implicit encoding")
    parser.add_argument("--max-new-tokens", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        with args.model.open("rb") as handle:
            raw = handle.read(MAX_MODEL_BYTES + 1)
        model = load_model(raw, expected_sha256=args.sha256,
            expected_tokenizer={"sha256": args.tokenizer_sha256, "revision": args.tokenizer_revision})
        output = generate(json.loads(args.prompt), model.parameters, max_new_tokens=args.max_new_tokens)
        print(json.dumps({"schema": "tiny-causal-generation/v1", "model_sha256": model.artifact_sha256,
                          "config": model_config(model.parameters), "generated_tokens": output}, sort_keys=True))
        return 0
    except (ValueError, OSError, TypeError, AttributeError) as error:
        print(f"ERROR: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
