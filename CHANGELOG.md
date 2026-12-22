# Changelog

All notable changes to `brierbook` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

- Suite hygiene: added `deny.toml`, set crate `homepage` to `https://david-engelmann.github.io/scalepan/`, linked `cambist v1.0.0` + live WASM playground and the `scalepan` empirical report site, and decoupled `macos` from blocking GitHub Release creation in `release.yml`.

## [0.4.4] - 2026-12-10

### Changed
- Updated `README.md` (`Did It Actually Work`) and `assets/money-shot.svg` with strong-baseline `scalepan` v0.5 margins, multi-seed spreads, and honest verdicts.

## [0.4.3] - 2026-12-09

### Fixed
- Aligned the `scalepan` Q5 herding figure in `README.md` (`0.0056` vs `0.1434` Brier loss), clarified panel `effective_n` wording in `README.md` and `assets/money-shot.svg`, and used `score_bts` in the Python quickstart.
- Removed the redundant `package.homepage` key from `crates/brierbook/Cargo.toml` to eliminate the Cargo manifest warning.

### Documentation
- Updated `docs/README.md` table descriptions.

## [0.4.2] - 2026-12-09

### Documentation
- Added one-line `pip install brierbook` and `cargo add brierbook` install commands to the top of the `README.md` quickstart, `docs/README.md`, and `docs.rs` crate docs.

## [0.4.1] - 2026-12-08

### Fixed
- Switched relative `README.md` asset and documentation links to canonical GitHub URLs so images and links render on `crates.io` and PyPI.
- **Snapshot deserialization could be driven into an allocation
  abort by a corrupt count field.** `Market::from_bytes` and
  `CategoricalMarket::from_bytes` fed wire counts (`n_settled`,
  `n_open`, per-market forecast and active-entry counts) directly
  into `Vec`/`HashMap::with_capacity`, and the pair-moment block
  pre-allocated `48 * m^2` bytes for a judge count `m` allowed up
  to 10,000. A single mutated length byte produced a snapshot
  requesting ~3.6e14 bytes, aborting the process instead of
  returning `InvalidSnapshot`. Found by the Phase 1 mutation fuzz.
  Every count is now bounded by the remaining input bytes (the
  pair-moment block by its exact 48-bytes-per-entry wire size)
  before any allocation, including judge-count and categorical
  outcome-vector headers (regression-tested in `phase1_oracles`).

### Changed
- Added `homepage` metadata to `crates/brierbook/Cargo.toml` and updated `Cargo.lock` (`serde` / `serde_core` `1.0.230` and `serde_json` `1.0.157`).
- Launch-readiness packaging & polish: `crates/brierbook/LICENSE` for clean `.crate` archives, Python package `__version__`, live CI badge in `README.md`, automated GitHub Release artifact upload in `release.yml`, `__repr__` across stateful Python classes.
- Upgraded `brierbook-py` Python bindings from `pyo3 0.24` to `pyo3 0.30.1` (`abi3-py39`), added `docs/` API reference and index, and refreshed `assets/demo.svg` via `docs/demo/capture.py`.

### Added
- Phase 1 correctness hardening (brief §5, gates G1-G4):
  `crates/brierbook/tests/phase1_oracles.rs` (10 tests) checks
  categorical simplex membership and outcome-permutation
  equivariance, the exact K = 2 reduction to the binary market,
  the bankroll floor across 200 adversarial settlements with
  closed-form Brier/log market losses and per-judge scores, BTS
  score decomposition against Prelec's definitions (mean
  information score = KL >= 0, mean prediction score <= 0 by
  Gibbs), RBTS symmetry and judge-permutation equivariance, LMSR
  cost/shift/price identities, and 10,000-mutation `from_bytes`
  fuzzes of both market types that must never panic. Test counts:
  **13 Rust** (3 unit + 10 integration), **12 Python**.

## [0.4.0] - 2026-12-01

### Added
- `calibration_report(judge_id)` on `Market` and
  `CategoricalMarket`, returning a `CalibrationReport`: ten
  equal-width reliability bins (count, mean stated probability,
  observed frequency per bin), the total observation count, and
  the expected and maximum calibration errors (ECE / MCE). The
  binary market records one observation per settled forecast; the
  categorical market records one per class (stated class
  probability vs the class indicator), the standard per-class
  pooling. Bins are lifetime counts, like `cum_brier_losses`, and
  persist through snapshots (binary snapshots gain a trailing
  calibration section; legacy snapshots restore with empty bins).
- Oracles: `crates/brierbook/tests/phase2_calibration.rs`
  (8 tests): hand-computed binary and categorical calibration
  reports; the K = 2 categorical/binary correlation equality
  asserted after every settle at two forgetting factors;
  streaming centered moments against a two-pass batch
  recomputation; a shared-bias anti-phase stream where the
  uncentered cosine exceeds 0.5 while the centered correlation
  is below -0.9; snapshot round-trips and legacy truncations for
  both new sections; a 10,000-mutation fuzz that also exercises
  restored categorical markets, including settling a restored
  open market; and serde-restore invariant enforcement for the
  pair means. Test counts: **21 Rust** (3 unit + 18 integration,
  plus 1 doc test), **15 Python**.
- Benchmark: `bench_council_vs_majority.py` gains a calibration
  leg reporting each judge's ECE/MCE over the 600 trials (the
  blind-spot LLM judges land at ECE 0.318-0.346, the calibrated
  judge at 0.0302). The headline result reproduces exactly
  (brierbook 0.1422 Brier / 82.17% accuracy vs 63.00% majority).

### Changed
- **Categorical residual correlation is now the centered Welford
  estimator**, the same recursion the binary `Market` runs,
  applied componentwise to the per-class residual vectors with
  per-pair running vector means. The previous update accumulated
  uncentered residual inner products, so two judges sharing a
  systematic bias read as strongly correlated even when their
  deviations were independent or opposed; centering removes the
  shared mean before the correlation is formed. At K = 2 the
  categorical moments are exactly twice the binary ones (the
  residual vector is `(-r, r)`), so the shrunk correlation agrees
  with the binary market's to within rounding on the mirrored
  stream (asserted at 1e-12; the quote path's simplex
  normalization perturbs inputs by about an ulp).
  Categorical consensus weights and `effective_n` therefore change
  on streams where the old cosine-style estimate differed from
  the centered correlation. Snapshots gain a trailing pair-means
  section; legacy snapshots restore with empty means (the banked
  scalar moments are kept, and centering restarts from zero).

### Fixed
- Restore hardening for the new snapshot sections and one
  pre-existing hole the slice's red team surfaced. The pair-means
  section's byte budget is checked before any allocation (its
  size scales with the wire's `n_outcomes`, so allocating first
  would let a crafted snapshot amplify into a huge allocation);
  calibration bins restore only when each bin's forecast and
  outcome sums lie in `[0, count]` and the count does not exceed
  2^53, which honestly recorded bins always satisfy; a serde
  restore whose pair-mean vectors are not exactly `n_outcomes`
  long has those entries rebuilt at the first settle instead of
  panicking by index. Pre-existing: open-market judge indices in
  both markets' snapshots are now range-checked at restore (a
  mutated index previously parsed cleanly and panicked at the
  first settle of that market).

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
