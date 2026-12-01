<div align="center">

![brierbook — Correlation-Discounted LMSR & Truth Serum](./assets/banner.jpg)

# brierbook

**Sybil-resistant multi-judge forecasting markets, correlation discounting, and Bayesian Truth Serum for LLM councils.**

[![Crates.io](https://img.shields.io/crates/v/brierbook.svg?style=flat-square&logo=rust)](https://crates.io/crates/brierbook)
[![PyPI](https://img.shields.io/pypi/v/brierbook.svg?style=flat-square&logo=python&logoColor=white)](https://pypi.org/project/brierbook/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B%20(abi3)-3776AB?style=flat-square&logo=python&logoColor=white)](https://pypi.org/project/brierbook/)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-10B981?style=flat-square&logo=rust)](./crates/brierbook/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-8B5CF6?style=flat-square)](./LICENSE)

[**Quickstart**](#quickstart) · [**Money Shot & Benchmarks**](#benchmark-5-judge-council-under-shared-blind-spots) · [**Mathematical Spec**](#mathematical-specification) · [**API Reference**](#api-reference) · [**Agent Economics Suite**](#the-agent-economics-suite)

</div>

---

## Why `brierbook` Exists

Condorcet's Jury Theorem assumes voters make **independent** errors. Multi-agent LLM judge councils violate that assumption constantly: three prompt variants or fine-tunes from overlapping pretraining corpora share systematic blind spots ($\hat{\rho} \to 0.99$) and routinely outvote a single calibrated verifier 3-to-1 under `majority_vote` or equal averaging.

Named after Glenn **Brier**'s (1950) strictly proper scoring rule and Robin Hanson's **LMSR** market orderbook, `brierbook` tracks online empirical-Bayes shrunk residual correlations across settled markets, collapses correlated clone weights ($N_{\text{eff}}$), compounds calibrated judges' bankrolls via strictly proper Brier/Log settlement, and provides Dražen Prelec's (2004) **Bayesian Truth Serum** (`score_bts`) to surface "surprisingly common" minority expert answers when ground truth is unavailable.

![brierbook council vs majority vote money shot](./assets/money-shot.svg)

---

## Live Terminal Session

![brierbook live terminal session](./assets/demo.svg)

---

## Installation

### Python (`PyPI` — prebuilt `abi3` wheels)

```bash
pip install brierbook
# or with uv:
uv add brierbook
```

### Rust (`crates.io` — zero Python dependencies)

```bash
cargo add brierbook
```

---

## Quickstart

### Python

```python
from brierbook import Market, score_bts

# 1. Persistent correlation-discounted LMSR forecasting market
market = Market(
    judges=["llm_a", "llm_b", "llm_c", "fast_cal", "det_signal"],
    kelly_fraction=0.25,
    corr_penalty=1.0,
    shrinkage_k=10.0,
    scoring_rule="brier",
)

quote = market.quote("pr_482", {
    "llm_a": 0.88, "llm_b": 0.87, "llm_c": 0.89,
    "fast_cal": 0.22, "det_signal": 0.10,
})
print(quote.p_market, quote.effective_n, quote.weights)

report = market.settle("pr_482", outcome=0)

# 2. Label-free Prelec (2004) Bayesian Truth Serum
bts = score_bts(
    reports=[0, 0, 0, 0, 1],
    peer_predictions=[[0.95, 0.05]] * 4 + [[0.80, 0.20]],
)
assert bts.winning_option == 1  # minority expert wins ("surprisingly common")
```

### Rust

```rust
use std::collections::BTreeMap;
use brierbook::{score_bts, Market, ScoringRule};

fn main() -> Result<(), brierbook::BrierbookError> {
    let judges = vec!["llm_a".into(), "llm_b".into(), "fast_cal".into()];
    let mut market = Market::new(judges, 100.0, 50.0, 0.25, 1.0, 10.0, 1.0, ScoringRule::Brier)?;

    let preds = BTreeMap::from([
        ("llm_a".into(), 0.85),
        ("llm_b".into(), 0.84),
        ("fast_cal".into(), 0.25),
    ]);
    let consensus = market.quote("m1", &preds)?;
    let _report = market.settle("m1", 0)?;
    assert!(consensus.effective_n <= 3.0);

    let bts = score_bts(&[0, 0, 1], &[vec![0.9, 0.1], vec![0.9, 0.1], vec![0.67, 0.33]])?;
    assert_eq!(bts.winning_option, 1);
    Ok(())
}
```

### New in v0.3.0: K-Outcome `CategoricalMarket`

```python
from brierbook import CategoricalMarket

cm = CategoricalMarket(["cal", "clone_1", "clone_2"], n_outcomes=3, use_cholesky=True)
q = cm.quote("triage_42", {
    "cal": [0.8, 0.1, 0.1],
    "clone_1": [0.1, 0.8, 0.1],
    "clone_2": [0.1, 0.8, 0.1],
})
print(q.probs, q.effective_n)
report = cm.settle("triage_42", 0)
print(report.scores, report.bankrolls)
```

```rust
use std::collections::BTreeMap;
use brierbook::{CategoricalMarket, ScoringRule};

let judges = vec!["cal".to_owned(), "clone_1".to_owned(), "clone_2".to_owned()];
let mut cm = CategoricalMarket::new(judges, 3, 100.0, 50.0, 0.25, 1.0, 10.0, 1.0, ScoringRule::Brier).unwrap();
let preds = BTreeMap::from([
    ("cal".to_owned(), vec![0.8, 0.1, 0.1]),
    ("clone_1".to_owned(), vec![0.1, 0.8, 0.1]),
    ("clone_2".to_owned(), vec![0.1, 0.8, 0.1]),
]);
let q = cm.quote("triage_42", &preds).unwrap();
assert!((q.probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
let _report = cm.settle("triage_42", 0).unwrap();
```

> [!NOTE]
> Categorical residual correlation is the centered Welford estimator, consistent with binary `Market` (see "New in v0.4.0" below). Before v0.4.0 it was an uncentered inner product of residual vectors, which mistook a shared bias for correlation.

### New in v0.4.0: Calibration Reports and Centered Categorical Correlation

`calibration_report(judge_id)` on both markets returns a `CalibrationReport`: ten equal-width reliability bins over the judge's settled forecasts (per bin: count, mean stated probability, observed frequency), the observation count, and the expected and maximum calibration errors (`ece`, `mce`). The binary market records one observation per settled market; the categorical market records one per class (stated class probability vs the class indicator), the standard per-class pooling.

```python
rep = market.calibration_report("llm_a")
print(rep.ece, rep.mce, rep.observations)
for b in rep.bins:
    print(b.lower, b.upper, b.count, b.mean_forecast, b.observed_frequency)
```

```rust
let rep = market.calibration_report("llm_a")?;
assert_eq!(rep.bins.len(), 10);
println!("ece={} mce={} n={}", rep.ece, rep.mce, rep.observations);
```

The categorical residual correlation now uses the same centered Welford estimator as the binary market, applied componentwise to the per-class residual vectors with the running vector means carried per judge pair. A shared bias (both judges systematically overpredicting the same class) no longer reads as correlation, and at K = 2 the categorical correlation agrees with the binary market's on the mirrored stream to within rounding (asserted at 1e-12), because the K = 2 residual vector is `(-r, r)` for the binary residual `r` and the factor of two cancels in the correlation.

---

## Architecture & Aggregation Pipeline

```mermaid
flowchart LR
    P["Judge Forecasts p_i ∈ [0, 1]<br/>+ Active Bankrolls B_i"] --> CORR["Shrunk Residual Correlation Matrix<br/>ρ̂_ij = (n_ij / (n_ij + κ)) corr(r_i, r_j)"]
    CORR --> DISC["Correlation-Discounted Weights<br/>w_i = B_i / (1 + γ Σ max(0, ρ̂_ij))"]
    DISC --> LMSR["Log-Odds LMSR Equilibrium<br/>p_market = σ(Σ w_i logit(p_i) / Σ w_i)"]
    LMSR --> SET["Proper Settlement (Brier / Log)<br/>B_i ← max(B_floor, B_i exp(η(s_i - s̄)))"]
    SET --> CORR
```

---

## Mathematical Specification

### 1. Correlation-Discounted LMSR Consensus & Proper Settlement

On settled binary outcome $y_m \in \{0, 1\}$, judge residuals $r_{i,m} = p_{i,m} - y_m$ update online Welford co-moments shrunk toward zero across jointly observed markets $n_{ij}$:

$$\hat{\rho}_{ij} = \frac{n_{ij}}{n_{ij} + \kappa}\operatorname{corr}(r_i, r_j), \qquad \hat{\rho}_{ii} = 1$$

For active judges $i \in A$ with bankroll shares $u_i = B_i / \sum_{k \in A} B_k$:

$$w_i = \frac{B_i}{1 + \gamma \sum_{j \in A, j \ne i} \max(0, \hat{\rho}_{ij})}, \qquad N_{\text{eff}} = \frac{1}{\sum_{i, j \in A} u_i u_j \max(0, \hat{\rho}_{ij})}$$

Clipping forecasts to $[\epsilon, 1 - \epsilon]$ ($\epsilon = 10^{-6}$), the LMSR equilibrium and log-sum-exp stabilized cost are

$$\theta^* = \frac{\sum_{i \in A} w_i \operatorname{logit}(p_i)}{\sum_{i \in A} w_i}, \qquad p_{\text{market}} = \sigma(\theta^*), \qquad C(q) = b \ln\!\big(e^{q_1/b} + e^{q_0/b}\big)$$

Upon `settle(market_id, y)`, each judge receives strictly proper score $s_i = -(p_i - y)^2$ (`"brier"`) or $s_i = y\ln p_i + (1-y)\ln(1-p_i)$ (`"log"`), updating wealth via $B_i \leftarrow \max\!\big(B_{\text{floor}},\, B_i \exp(\eta(s_i - \bar{s}))\big)$.

### 2. Prelec (2004) Bayesian Truth Serum (`score_bts`)

For $N$ judges endorsing discrete option $c_r \in \{0, \dots, K-1\}$ with peer predictions $y^r \in \Delta^{K-1}$:

$$\bar{x}_k = \frac{\#\{r : c_r = k\} + \epsilon}{N + K\epsilon}, \qquad \tilde{y}_k = \exp\!\left(\frac{1}{N}\sum_{r=1}^N \ln y^r_k\right), \qquad \bar{y}_k = \frac{\tilde{y}_k}{\sum_j \tilde{y}_j}$$

$$S^r = \ln\!\left(\frac{\bar{x}_{c_r}}{\bar{y}_{c_r}}\right) + \sum_{k=0}^{K-1} \bar{x}_k \ln\!\left(\frac{y^r_k}{\bar{x}_k}\right)$$

---

## API Reference

| Type / Function | Signature | Description |
| :--- | :--- | :--- |
| `Market` | `(judges, ..., forgetting_factor=1.0, extremization=1.0, use_cholesky=False, max_settled_history=100000)` | Persistent multi-judge LMSR market with optional Cholesky precision pooling, log-odds extremization, EWMA forgetting, and `pickle` snapshots. |
| `market.quote` / `submit_forecast` | `(market_id, predictions \| judge_id, prob) -> Consensus` | Synchronous batch or incremental streaming consensus (`p_market`, `effective_n`, `weights`, `entropy`, `lmsr_cost`). |
| `market.settle` | `(market_id, outcome) -> SettlementReport` | Settles binary outcome `0`/`1`, updating bankrolls and shrunk residual correlations. |
| `market.judge_stats` | `() -> dict[str, JudgeStats]` | Per-judge `bankroll`, `markets_settled`, `cumulative_score`, `mean_brier_loss`, `effective_weight`. |
| `market.calibration_report` | `(judge_id) -> CalibrationReport` | Ten reliability bins (`count`, `mean_forecast`, `observed_frequency`) plus `observations`, `ece`, `mce` over the judge's settled forecasts. |
| `CategoricalMarket` | `(judges, n_outcomes, initial_bankroll=100.0, ..., use_cholesky=False, max_settled_history=100000)` | Multi-class $K$-outcome simplex ($\Delta^{K-1}$) LMSR market (`pickle`-able). |
| `cm.quote` / `submit_forecast` / `settle` | `(...) -> CategoricalConsensus \| CategoricalSettlement` | Simplex consensus (`probs` on $\Delta^{K-1}$, `effective_n`) and multi-class Brier/Log Kelly settlement. |
| `cm.calibration_report` | `(judge_id) -> CalibrationReport` | Per-class pooled reliability bins and ECE/MCE over the judge's settled forecasts. |
| `score_bts` / `score_rbts` | `(reports, peer_predictions) -> BtsResult` | Prelec (2004) BTS ($N \ge 2$) and Witkowski & Parkes (2012) small-council Robust BTS ($N \ge 3$). |

---

## Benchmark: 5-Judge Council Under Shared Blind Spots

Reproduce locally with `./.venv/bin/python benchmarks/bench_council_vs_majority.py`:

```text
brierbook 5-Judge Council Benchmark (600 trials, 3 correlated blind-spot judges + 2 independent)
--------------------------------------------------------------------------
Aggregator                     Mean Brier    Mean LogLoss       Accuracy
--------------------------------------------------------------------------
brierbook (corr-LMSR)              0.1422          0.4369         82.17%
Equal-weight average               0.2159          0.6153         63.00%
Majority vote                      0.3700          0.5988         63.00%
--------------------------------------------------------------------------
Final bankrolls: det_signal=575.4, fast_cal=20.8, llm_a=5.0, llm_b=5.0, llm_c=5.0
Calibration (10-bin reliability over settled forecasts):
  llm_a        ECE 0.3180  MCE 0.9128  (600 obs)
  llm_b        ECE 0.3187  MCE 0.9119  (600 obs)
  llm_c        ECE 0.3462  MCE 0.9143  (600 obs)
  fast_cal     ECE 0.0302  MCE 0.1199  (600 obs)
  det_signal   ECE 0.0618  MCE 0.0700  (600 obs)
```

<!-- bench-provenance:start -->
> **Library time:** median **11.20 ms** (IQR 6.34–48.20 ms) over 5 runs · wall time 83.40 ms · AMD EPYC 9D25 (Muse VM, shared) · rustc 1.91.1 · Python 3.12.3 · outcome lines verified identical across all runs · [raw results](./benchmarks/results/latest.json)
<!-- bench-provenance:end -->

---

## The Agent Economics Suite

`brierbook` is part of an eleven-library pure-Rust + Python microeconomic stack for reliable multi-agent systems:

| Library | Mechanism | Production Problem Solved |
| :--- | :--- | :--- |
| [**`chow`**](https://github.com/david-engelmann/chow) | Costly State Verification & Bellman Cascades | Routes noisy inspection tiers & Stackelberg spot audits (`-75.0%` cost vs. static cutoff). |
| [**`wald`**](https://github.com/david-engelmann/wald) | Anytime-Valid Betting E-Processes & A/B | Sequential evals, drift detectors & `e-BH` FDR (`-63.6%` samples, valid $\alpha \le 5\%$). |
| **`brierbook`** *(this repo)* | Cholesky Correlation LMSR & Truth Serum | Discounts correlated LLM judge clones + small-$N$ RBTS (`82.2%` vs. `63.0%` majority vote). |
| [**`kantor`**](https://github.com/david-engelmann/kantor) | Picard Min-Cut & Shadow-Price Context Compiler | Exact DAG ancestor closures with KV-cache & spam pricing (`100.3%` util @ `19.0%` cost). |
| [**`deror`**](https://github.com/david-engelmann/deror) | Karma Clearinghouse, Bundles & Cycle Netting | Non-monetary Gale-Shapley / Walrasian locks & deadlock swaps (`1.0 ep` p99, `0` lockouts). |
| [**`pigou`**](https://github.com/david-engelmann/pigou) | EIP-1559 Congestion Tolls & Naor Admission | Multi-resource token base-fees & queue tolls (`0` HTTP 429 storms, live `kantor` $\lambda_t$). |
| [**`weitzman`**](https://github.com/david-engelmann/weitzman) | Pandora's Box Optimal Sequential Search | Exact reservation-price Best-of-$N$ & DAG probing (`>55%` compute saved vs. fixed Best-of-$N$). |
| [**`harsanyi`**](https://github.com/david-engelmann/harsanyi) | Counterfactual DAG Shapley & Agent Pruning | Order-ideal Harsanyi attribution, synergy matrices & deadweight subagent pruning. |
| [**`vickrey`**](https://github.com/david-engelmann/vickrey) | Second-Score Auctions, VCG & Escrows | Multi-attribute subagent procurement & Holmström–Laffont anti-shirking bonds. |
| [**`kamenica`**](https://github.com/david-engelmann/kamenica) | Rational Inattention & Persuasion Auditing | Blahut–Arimoto telemetry compression & selective-disclosure sycophancy detection. |
| [**`walras`**](https://github.com/david-engelmann/walras) | Fisher DRF & Arrow–Debreu General Equilibrium | Multi-resource Eisenberg–Gale / Leontief DRF shadow prices & 11-crate full-stack clearing. |

---

## License

MIT License — Copyright (c) 2026 David Engelmann. See [LICENSE](./LICENSE).
