# Changelog

All notable changes to `brierbook` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-11-27

### Added
- Pure-Rust `brierbook` crate (`#![forbid(unsafe_code)]`) implementing persistent multi-judge correlation-discounted LMSR forecasting markets (`Market`).
- Online pairwise Welford residual correlation tracker with empirical-Bayes shrinkage toward zero (`shrinkage_k`) and effective independent judge count (`effective_n`).
- Strictly proper Brier (`"brier"`) and Logarithmic (`"log"`) settlement with bounded multiplicative Kelly bankroll updates.
- Prelec (2004) Bayesian Truth Serum (`score_bts`) for label-free multi-option truth discovery.
- `PyO3` (`abi3-py39`) Python bindings with complete PEP 484 `.pyi` stubs and `py.typed`.
