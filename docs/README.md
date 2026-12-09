# brierbook docs

This folder documents the `brierbook` crate and its Python bindings. Every page names the types and functions in [`crates/brierbook/src/lib.rs`](../crates/brierbook/src/lib.rs) that implement each mechanism.

## Install

```sh
pip install brierbook   # Python 3.9+ (prebuilt wheels)
cargo add brierbook   # Rust
```

| Page | What it covers |
| :--- | :--- |
| [results.md](./results.md) | The problem, why it matters now, the mechanism, and measured results, each with the command that produces it |
| [api.md](./api.md) | Every public type and function, its parameters, defaults, result fields, snapshots, and errors |
| [how-it-works.md](./how-it-works.md) | The quickstart weights, effective judge count, consensus and truth serum scores worked by hand, with a block that prints each result |
| [../examples/README.md](../examples/README.md) | An index of the examples |
| [../README.md](../README.md) | Overview, reproducible `cargo run` quickstart, scope table, math specification, and benchmark |
| [../crates/brierbook/examples/quickstart.rs](../crates/brierbook/examples/quickstart.rs) | The Rust quickstart shown in the README |
| [../examples/quickstart.py](../examples/quickstart.py) | The matching flow through the Python `abi3` bindings |
| [../examples/categorical_and_calibration.py](../examples/categorical_and_calibration.py) | Clone discounting on a three-class market and per-judge calibration reports |
| [../examples/council_ablation.py](../examples/council_ablation.py) | The benchmark replayed with each part of the mechanism switched off in turn |
| [../examples/small_council_truth_serum.py](../examples/small_council_truth_serum.py) | `score_bts` and `score_rbts` on a three-judge panel |
| [../examples/snapshot_and_resume.py](../examples/snapshot_and_resume.py) | Saving and restoring a trained market with `to_bytes` and `pickle` |
| [../crates/brierbook/tests/phase1_oracles.rs](../crates/brierbook/tests/phase1_oracles.rs) | Oracle tests checking properness, Cholesky clone invariance, and binary snapshot fuzzing |
| [../crates/brierbook/tests/phase2_calibration.rs](../crates/brierbook/tests/phase2_calibration.rs) | Tests for 10-bin calibration reports (`ECE`/`MCE`) and centered categorical Welford correlation |
| [../benchmarks/bench_council_vs_majority.py](../benchmarks/bench_council_vs_majority.py) | 5-judge council benchmark, with recorded provenance in [../benchmarks/results/latest.json](../benchmarks/results/latest.json) |
| [demo/capture.py](./demo/capture.py) | Renders a real command's stdout to an SVG, used for [../assets/demo.svg](../assets/demo.svg) |
| [../CHANGELOG.md](../CHANGELOG.md) | Release history from `0.1.0` through `0.4.0` |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | Local formatting, clippy, rustdoc, stubtest, mypy, and test checks |
| [math.md](./math.md) | Formal equations, decision rules, and theoretical guarantees |

Running `cargo doc --no-deps -p brierbook --open` builds the full Rust API reference locally from source comments.

## The three parts

1. **Correlation-discounted LMSR markets (`Market` and `CategoricalMarket`).** Judges submit probability forecasts on binary (`p in [0, 1]`) or $K$-class simplex (`probs in Delta^{K-1}`) questions. Across settled outcomes, `brierbook` maintains centered online Welford residual correlations shrunk toward zero (`shrinkage_k`) with optional EWMA forgetting (`forgetting_factor`), discounts correlated clones via row-sum penalties or Cholesky precision pooling (`use_cholesky`), and updates bankrolls under strictly proper Brier or Log scoring. See [api.md](./api.md#binary-market) and [api.md](./api.md#categorical-market).
2. **Reliability calibration diagnostics (`calibration_report`).** Both market types track ten equal-width `[0.0, 0.1), ..., [0.9, 1.0]` forecast reliability bins per judge over settled markets and report observation counts alongside expected (`ece`) and maximum (`mce`) calibration error. See [api.md](./api.md#calibration-reports).
3. **Label-free truth serums (`score_bts` and `score_rbts`).** When ground-truth outcomes cannot be observed, Prelec's (2004) Bayesian Truth Serum (`score_bts`, $N \ge 2$) and Witkowski & Parkes's (2012) Robust BTS (`score_rbts`, $N \ge 3$) combine categorical endorsements with peer predictions to surface `"surprisingly common"` minority expert answers. See [api.md](./api.md#truth-serums).
