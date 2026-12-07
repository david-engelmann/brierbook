# brierbook examples

Each Python example runs against the bindings built as in the README's [Python build](../README.md#install--docs). Run one with `python examples/<name>.py`.

| Example | What it shows |
| :--- | :--- |
| [quickstart.py](./quickstart.py) | Two cloned judges discounted against one calibrated judge on a binary market, then a `score_bts` poll with no ground truth |
| [categorical_and_calibration.py](./categorical_and_calibration.py) | Two cloned judges discounted on a three-class `CategoricalMarket`, and `calibration_report` for two judges |
| [council_ablation.py](./council_ablation.py) | The README benchmark's 600 questions replayed with the correlation discount or bankroll learning switched off, and with Cholesky pooling switched on |
| [small_council_truth_serum.py](./small_council_truth_serum.py) | `score_bts` and `score_rbts` ranking answers from a three-judge panel with no ground truth |
| [snapshot_and_resume.py](./snapshot_and_resume.py) | A trained market saved with `to_bytes` and `pickle`, restored, and checked to quote and settle the same as the original |

The Rust example is [crates/brierbook/examples/quickstart.rs](../crates/brierbook/examples/quickstart.rs). Run it with `cargo run -q -p brierbook --example quickstart`.

[docs/how-it-works.md](../docs/how-it-works.md) works the quickstart by hand.

## Output of the newer examples

```sh
python examples/council_ablation.py
```

Output:

```text
benchmark settings             first 50 Brier 0.2148  all 600 Brier 0.1422  LogLoss 0.4369  Accuracy 82.17%
no correlation discount        first 50 Brier 0.2225  all 600 Brier 0.1432  LogLoss 0.4391  Accuracy 81.50%
no bankroll learning           first 50 Brier 0.2719  all 600 Brier 0.2266  LogLoss 0.6419  Accuracy 63.00%
benchmark settings, Cholesky   first 50 Brier 0.1555  all 600 Brier 0.1431  LogLoss 0.4289  Accuracy 79.50%
```

[docs/results.md](../docs/results.md#which-part-does-the-work) explains what these four lines show.

```sh
python examples/small_council_truth_serum.py
```

Output:

```text
score_bts  winning_option=1 option_scores=[-0.4228, 0.6758] judge_scores=[-0.4228, -0.4228, 0.6758]
score_rbts winning_option=1 option_scores=[-0.3962, -0.1725] judge_scores=[-0.3962, -0.3962, -0.1725]
```

```sh
python examples/snapshot_and_resume.py
```

Output:

```text
snapshot size: 1668 bytes
original    p_market=0.236322 effective_n=1.092868 bankrolls={'calibrated': 264.3867, 'clone_a': 19.5727, 'clone_b': 19.5727}
from_bytes  p_market=0.236322 effective_n=1.092868 bankrolls={'calibrated': 264.3867, 'clone_a': 19.5727, 'clone_b': 19.5727}
from_pickle p_market=0.236322 effective_n=1.092868 bankrolls={'calibrated': 264.3867, 'clone_a': 19.5727, 'clone_b': 19.5727}
settled ids survive the round trip: market 'm_0' is already settled
```

All three copies quote the same consensus, settle to the same bankrolls, and refuse to settle a question the original already settled.
