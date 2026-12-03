# brierbook API reference

All items live in [`crates/brierbook/src/lib.rs`](../crates/brierbook/src/lib.rs). Every fallible Rust call returns `Result<_, BrierbookError>`, and the Python bindings in [`crates/brierbook-py`](../crates/brierbook-py/src/lib.rs) raise `ValueError` with the same message. Python parameter defaults below match [`__init__.pyi`](../crates/brierbook-py/python/brierbook/__init__.pyi).

## Scoring rule and LMSR helper

### `ScoringRule`

Selects the strictly proper settlement rule:

- `ScoringRule::Brier` (`"brier"` in Python, default): binary score $s_i = -(p_i - y)^2 \in [-1, 0]$; categorical score $s_i = -\frac{1}{2}\sum_{k=0}^{K-1}(p_{i,k} - \mathbb{I}[y=k])^2 \in [-1, 0]$.
- `ScoringRule::Log` (`"log"` in Python): binary score $s_i = y\ln p_i + (1-y)\ln(1-p_i)$; categorical score $s_i = \ln p_{i,y}$, with probabilities clamped to $[10^{-6}, 1 - 10^{-6}]$.

In Rust, `"brier"` and `"log"` (case-insensitive) parse via `FromStr`.

### `lmsr_cost(q0, q1, liquidity_b)`

Rust helper computing Robin Hanson's binary Logarithmic Market Scoring Rule cost $b \ln(e^{q_0/b} + e^{q_1/b})$ via log-sum-exp stabilization without overflow.

## Binary market

### `Market::new(...)` and `Market::with_options(...)`

`Market::new(judges, initial_bankroll, liquidity_b, kelly_fraction, corr_penalty, shrinkage_k, bankroll_floor, scoring_rule)` constructs a persistent binary market with `forgetting_factor = 1.0`, `extremization = 1.0`, `use_cholesky = false`, and `max_settled_history = 100_000`. `Market::with_options(...)` exposes all twelve parameters explicitly, matching the Python constructor:

```python
Market(
    judges,
    initial_bankroll=100.0,
    liquidity_b=50.0,
    kelly_fraction=0.25,
    corr_penalty=1.0,
    shrinkage_k=10.0,
    bankroll_floor=1.0,
    scoring_rule="brier",
    forgetting_factor=1.0,
    extremization=1.0,
    use_cholesky=False,
    max_settled_history=100000,
)
```

Validation rules:
- `judges` must be non-empty, with unique non-whitespace judge IDs.
- `initial_bankroll > 0`, `liquidity_b > 0`, `kelly_fraction >= 0`, `corr_penalty >= 0`, `shrinkage_k >= 0`.
- `0 < bankroll_floor <= initial_bankroll`.
- `forgetting_factor in (0, 1]`, `extremization > 0`.

### `Market::quote(market_id, predictions)` and `Market::submit_forecast(market_id, judge_id, probability)`

`quote` records or updates a batch of judge probabilities (`[0, 1]`) on `market_id` (`market_id` must be non-empty and not already settled, within the `max_settled_history` FIFO window) and returns the current `Consensus`. `submit_forecast` updates a single judge incrementally on `market_id` and returns the updated `Consensus`.

`Consensus` fields:
- `market_id`: question identifier.
- `p_market`: correlation-discounted log-odds consensus probability in `(0, 1)`.
- `effective_n`: effective independent judge count $N_{\text{eff}} \in (0, |A|]$ over active judges $A$.
- `weights`: normalized judge weights summing to `1.0`.
- `entropy`: binary Shannon entropy (in nats) of `p_market`.
- `lmsr_cost`: implied LMSR cost at equilibrium log-odds.

### `Market::settle(market_id, outcome)`

Settles an open `market_id` against binary `outcome` (`0` or `1`; Python also accepts `bool`). Updates per-judge bankrolls, centered pairwise Welford residual co-moments, and 10-bin calibration counts. Returns a `SettlementReport` with `market_id`, `outcome`, `p_market`, per-judge `scores` and post-settlement `bankrolls`, `market_brier_loss`, and `market_log_loss`.

### `Market::judge_stats()` and `Market::residual_correlation(judge_a, judge_b)`

`judge_stats()` returns a map from judge ID to `JudgeStats` (`judge_id`, `bankroll`, `markets_settled`, `cumulative_score`, `mean_brier_loss`, and full-council `effective_weight`). `residual_correlation(a, b)` returns `1.0` when `a == b` and the empirical-Bayes shrunk Pearson residual correlation $\hat{\rho}_{ab} \in [-1, 1]$ otherwise (`0.0` before two shared settlements).

## Categorical market

### `CategoricalMarket::new(...)` and `CategoricalMarket::with_options(...)`

Multi-class generalization over $K = \text{n\_outcomes} \ge 2$ mutually exclusive classes. Parameters and validation match `Market`, plus `n_outcomes >= 2`. Each forecast vector passed to `quote` or `submit_forecast` must have length `n_outcomes`, finite entries in `[0, 1]`, and sum within `1e-5` of `1.0` (internally clamped and renormalized onto $\Delta^{K-1}$).

- `quote` / `submit_forecast` return `CategoricalConsensus` (`market_id`, `probs`, `effective_n`, `weights`, `entropy`, `lmsr_cost`).
- `settle(market_id, outcome)` requires `outcome < n_outcomes` and returns `CategoricalSettlement` (`market_id`, `outcome`, `probs`, `scores`, `bankrolls`, `market_brier_loss`, `market_log_loss`).
- `residual_correlation(a, b)` computes the shrunk centered componentwise Welford correlation over per-class residual vectors; at $K = 2$ it agrees with binary `Market::residual_correlation` to $10^{-12}$.

## Calibration reports

### `Market::calibration_report(judge_id)` and `CategoricalMarket::calibration_report(judge_id)`

Returns a `CalibrationReport` for a registered `judge_id`:
- `judge_id`: judge identifier.
- `bins`: 10 equal-width `CalibrationBinReport` entries (`[0.0, 0.1), ..., [0.9, 1.0]`), each with `lower`, `upper`, `count` (`f64`, a lifetime count that `forgetting_factor` does not decay), `mean_forecast` (`Option<f64>` / `float | None`, `None` when `count == 0`), and `observed_frequency` (`Option<f64>` / `float | None`).
- `observations`: total effective observations across all 10 bins (`1` per settled binary market; `K` per settled categorical market).
- `ece`: expected calibration error $\sum_b (n_b / N) |\bar{p}_b - \bar{y}_b|$ (`0.0` when `observations == 0`).
- `mce`: maximum calibration error $\max_{b : n_b > 0} |\bar{p}_b - \bar{y}_b|$ (`0.0` when `observations == 0`).

## Truth serums

### `score_bts(reports, peer_predictions)` and `score_rbts(reports, peer_predictions)`

Label-free categorical peer prediction when ground truth is unobserved:
- `reports`: slice/sequence of integer option indices `0..K` of length $N$ (`N >= 2` for `score_bts`; `N >= 3` for `score_rbts`).
- `peer_predictions`: $N$ probability vectors of length $K \ge 2$, each summing to `1.0` within `1e-5`.

Returns `BtsResult` with per-respondent `judge_scores`, `information_scores`, `prediction_scores`, endorsement-averaged `option_scores` (negative infinity for an option nobody picked), and `winning_option` (argmax of `option_scores`, where a tie within `1e-13` goes to the option more judges picked, then to the lower index). For `score_rbts` with `N <= 16`, each judge is scored against every ordered pair of distinct reference and peer judges and the scores are averaged. Above 16 it uses the fixed pairing `(i+1)%N`, `(i+2)%N`.

## Snapshots

`Market::to_bytes` / `Market::from_bytes` (header `BB02`) and `CategoricalMarket::to_bytes` / `CategoricalMarket::from_bytes` (header `BC03`) serialize full market state, open forecasts, settled FIFO history, Welford moments, and calibration bins. Corrupt or truncated bytes return `BrierbookError::InvalidSnapshot`. Both Python classes support `pickle.dumps` / `pickle.loads` through the same byte format.

## Errors

`BrierbookError` enumerates invalid parameters, empty or duplicate judge lists, unknown judge or market IDs, out-of-range probabilities or outcomes, already-settled markets, malformed peer-prediction matrices, and corrupt snapshots.
