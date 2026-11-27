# Contributing to `brierbook`

Contributions are welcome! `brierbook` maintains strict determinism (`BTreeMap` canonical ordering), log-sum-exp numerical stability, and `#![forbid(unsafe_code)]`.

## Local Verification Gates

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
./.venv/bin/maturin develop --manifest-path crates/brierbook-py/Cargo.toml
./.venv/bin/pytest tests/
./.venv/bin/python benchmarks/bench_council_vs_majority.py
```

## Engineering Rules

1. All LMSR cost and Bayesian Truth Serum geometric-mean normalizations must use `log-sum-exp`.
2. Canonicalize iteration order by judge registration index / `BTreeMap` so floating-point sums are bit-reproducible across platforms.
3. Keep `crates/brierbook` free of `pyo3`, network, and async dependencies.
