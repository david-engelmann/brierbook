# Changelog

All notable changes to `brierbook` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-11-28

### Added
- Multi-class simplex forecasting market (`CategoricalMarket`, `CategoricalConsensus`, `CategoricalSettlement`) on $\Delta^{K-1}$ ($K \ge 2$), with Cholesky/row-sum de-cloning, permutation-invariant residual inner-product correlation tracking, multi-class Brier/Log Kelly settlement, and `pickle` snapshot support.

## [0.2.0] - 2026-11-27

### Added
- Optional Cholesky SPD precision correlation discounting (`use_cholesky`), log-odds extremization (`extremization`), EWMA non-stationary drift forgetting (`forgetting_factor`), and bounded FIFO settled-market history (`max_settled_history`).
- Incremental asynchronous forecast arrival (`submit_forecast`) for streaming multi-latency judge councils.
- Witkowski & Parkes (2012) small-council Robust Bayesian Truth Serum (`score_rbts`), strictly proper for $N \ge 3$ judges.
- Python GIL release (`py.allow_threads`) and deterministic binary snapshots (`to_bytes` / `from_bytes` + `pickle` support).

## [0.1.0] - 2026-11-27

### Added
- Pure-Rust `brierbook` crate (`#![forbid(unsafe_code)]`) implementing persistent multi-judge correlation-discounted LMSR forecasting markets (`Market`).
- Online pairwise Welford residual correlation tracker with empirical-Bayes shrinkage toward zero (`shrinkage_k`) and effective independent judge count (`effective_n`).
- Strictly proper Brier (`"brier"`) and Logarithmic (`"log"`) settlement with bounded multiplicative Kelly bankroll updates.
- Prelec (2004) Bayesian Truth Serum (`score_bts`) for label-free multi-option truth discovery.
- `PyO3` (`abi3-py39`) Python bindings with complete PEP 484 `.pyi` stubs and `py.typed`.
