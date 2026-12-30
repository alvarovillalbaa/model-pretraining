# CPU initialization and prefix check

Python 3.12.14 executed the [full reference example](../../../references/december-family.md)
with seed 23, a 65,536-entry tokenizer binding and two input tokens.
The portable initialization SHA-256 was
`f3557b8d880fb127e0f256742b989cf1b032f14e2826a5fd53ce3cf7ae7228ce`.
Each row below records the highest-logit ID and the digest of all 65,536
float64 logits packed with `struct.pack("<65536d", *logits)`.

| Input and state | Top ID | SHA-256 |
|---|---:|---|
| [6] from empty cache | 518 | `f40d0c7290d401611c0ee1fa837ea527ed4251dd843751fa72fc71512702e538` |
| [65] after [6] | 37131 | `895b6d726c7567b89977e8fd1d472b69860ab5bd4706dc087f7e255b4641e5d8` |
| [6, 65] after restoring the initialization | 37131 | `895b6d726c7567b89977e8fd1d472b69860ab5bd4706dc087f7e255b4641e5d8` |

The two second-position tuples compared equal in the same interpreter.
Both paths use the same decoder. Independent implementations and trained
model reload remain unverified. No training, discovery or provider work ran.
The first exploratory software check used an all-zero tokenizer placeholder
and produced finite logits. Its external timing wrapper failed on a restricted
system clock query. The table uses the subsequent successful Python-only check.

Storage Guard measured 28.7 GiB free against 30 GiB. The standing LAB
exception covers its former LAB path. This relocated check required no
exception, installation, generated weights on disk or temporary files.
The process ended after 93.091 seconds with peak process RSS 22,315,008
bytes on macOS. This duration includes repeated forwards and serialization.
It is a resource record only.

Local source SHA-256 values are
`5f0ee1aa6a34078d97bb30d08857635d3be9b48ce28c00bbf4edff431484de57`
for `family.py` and
`1337fc64dbd5ed3a69bfba3debda130e95b519d73199137b9b617fe2acda56d8`
for `dense.py`. The working base was `ef4c4eb`. The December specifications
were read at `cf29391`. The working checkout retains earlier unpublished work.

## Differentiable graph checks

Six focused tests passed with pre-existing PyTorch 2.4.0 and Python 3.11.
The full graph used meta storage for 182 distinct parameter tensors, a
2 × 512 input, a 2 × 512 × 65,536 output and all 300,459,008 gradient
coordinates. Real CPU checks were restricted to isolated operators.
An embedding tile matched the final two initialized rows. Float64 RMSNorm
and grouped causal attention agreed with the streaming reference to absolute
tolerance 1e-12 on the authored fixture. A changed value affected its own
position while earlier queries and a later document stayed unchanged.
Backpropagating from a prefix left suffix gradients at zero.

```sh
PYTHONPATH=src python3.11 -B -m unittest discover -s tests/optional -p 'test_torch_dense.py'
```

Python 3.12 with site packages disabled also imported the adapter without
importing PyTorch. No installation, full-device allocation, training job,
optimization update, disk checkpoint or temporary export occurred. Full
numeric end-to-end equivalence, BF16 accuracy and training remain open.
The adapter SHA-256 was
`58cd221f1f120efd888b930af0bb173e808ea0481a259157597e561a50016acd`.
