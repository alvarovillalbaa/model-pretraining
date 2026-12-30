# Explicit response-mask check

Run from this checkout. Set `FIXTURE` to an independently supplied copy
of `examples/causal-response-v1.json` from ml-foundations. The [reader](../../src/model_pretraining/response_loss.py)
checks SHA-256 `b683c3be1887fac6f076072e69af9c33a43f3dac324ee204afdb24c39ac8cf7f`
before decoding. It imports no producer code.

```sh
PYTHONPATH=src python3 -B -m model_pretraining.response_loss "$FIXTURE"
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -p test_response_loss.py
```

Each row contains one document and its length includes the final EOS.
The target mask is indexed by token. Score logits at position t against
token t+1 only when that token is real and selected. Padding can use the
same ID as EOS because the length provides the boundary. The independent
[packed operator](../../src/model_pretraining/reference.py) still requires
distinct IDs. A fully masked document contributes zero. Reject a batch
with no targets.

In the Python 3.12 CPU replay, five transitions contributed across the
three rows. The mean was 1.0596634733096075 and maximum absolute error
was 2.23e-16 or less against the fixed terms and mean. The reader checks
exact target locations, counts and zero positions before accepting the
1e-12 numerical tolerance. [Negative controls](../../tests/unit/test_response_loss.py)
change the denominator, target shift and locations of nonzero terms.
This exercise covers precomputed logits only. No model, optimizer,
checkpoint, packed-kernel integration or installed package was exercised.
