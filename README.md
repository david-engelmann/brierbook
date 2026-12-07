<div align="center">

![brierbook, correlation-discounted LMSR and truth serum](./assets/banner.jpg)

# brierbook

**Sybil-resistant multi-judge forecasting markets, correlation discounting, and Bayesian Truth Serum for LLM councils.**

[![CI](https://github.com/david-engelmann/brierbook/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/brierbook/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B%20(abi3)-3776AB?style=flat-square&logo=python&logoColor=white)](./crates/brierbook-py/pyproject.toml)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-10B981?style=flat-square&logo=rust)](./crates/brierbook/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-8B5CF6?style=flat-square)](./LICENSE)

[**Quickstart**](#quickstart) · [**Benchmark**](#benchmark-5-judge-council-under-shared-blind-spots) · [**Mathematical Spec**](#mathematical-specification) · [**API Reference**](#api-reference) · [**Agent Economics Suite**](#the-agent-economics-suite)

</div>

---

`brierbook` combines probability forecasts from several judges into one, giving less weight to judges whose past errors move together and more bankroll to judges whose past forecasts scored well, and it can rank answers with Bayesian Truth Serum when no ground truth exists.

## Run It

From a fresh clone, with a stable Rust toolchain:

```sh
git clone https://github.com/david-engelmann/brierbook
cd brierbook
cargo run -q -p brierbook --example quickstart
```

Output:

```text
Consensus p_market=0.2363 effective_n=1.093 weights={"calibrated": 0.857153103827057, "clone_a": 0.07142344808647147, "clone_b": 0.07142344808647147}
BTS winning_option=1 option_scores=[-0.29351198213819807, 1.092783315958503]
```

The example is [`crates/brierbook/examples/quickstart.rs`](./crates/brierbook/examples/quickstart.rs). Two identical clones are wrong together on 12 of 24 settled questions while one calibrated judge puts 0.88 on the true outcome every time. On a 25th question the clones say 0.90 and the calibrated judge says 0.15. An equal-weight average would quote 0.65. `brierbook` gives the two clones a combined weight of 0.1428, counts the council as 1.093 effective judges and quotes 0.2363. The second line runs `score_bts` on a 5-judge poll with no ground truth. The one judge who picks option `1` predicts that 20% of peers will pick it, while the other four predict 5%. One in five did pick it, more than the crowd predicted, so option `1` wins as the surprisingly common answer. [docs/how-it-works.md](./docs/how-it-works.md) works both lines by hand.

### From Python

The crate is not on PyPI yet, so the Python module is built from the clone into a virtual environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install maturin
maturin develop --release --manifest-path crates/brierbook-py/Cargo.toml
```

Then, with that environment active:

```sh
python examples/quickstart.py
```

Output:

```text
Consensus p_market=0.2363, effective_n=1.093
Weights: {'calibrated': 0.8572, 'clone_a': 0.0714, 'clone_b': 0.0714}
BTS winning_option=1, option_scores=[-0.2935, 1.0928]
```

[`examples/quickstart.py`](./examples/quickstart.py) runs the same flow through the bindings. [`examples/categorical_and_calibration.py`](./examples/categorical_and_calibration.py) discounts two cloned judges on a three-class question and reads their calibration reports.

```sh
python examples/categorical_and_calibration.py
```

Output:

```text
before any settlement: probs [0.286, 0.571, 0.143], effective_n 3.000
after 30 settled questions: probs [0.733, 0.15, 0.117], effective_n 1.105
weights {'cal': 0.882, 'clone_1': 0.059, 'clone_2': 0.059}
cal: 90 observations, ECE 0.133, MCE 0.200
clone_1: 90 observations, ECE 0.200, MCE 0.300
```

## Scope

| In scope | Entry point |
| :--- | :--- |
| Persistent binary forecasting market with empirical-Bayes shrunk residual correlation discounting (row-sum or Cholesky precision pooling), log-odds extremization, and EWMA forgetting | `Market::new`, `Market::with_options`, `Market::quote`, `Market::submit_forecast` |
| Strictly proper binary Brier and logarithmic Kelly bankroll updates with floor protection | `Market::settle`, `ScoringRule`, `lmsr_cost` |
| Multi-class $K$-outcome simplex ($\Delta^{K-1}$) market with centered componentwise Welford residual correlation | `CategoricalMarket::new`, `CategoricalMarket::with_options`, `CategoricalMarket::quote`, `CategoricalMarket::submit_forecast`, `CategoricalMarket::settle` |
| Per-judge wealth, mean Brier loss, pairwise shrunk residual correlations, and 10-bin ECE/MCE reliability reports | `Market::judge_stats`, `Market::residual_correlation`, `Market::calibration_report`, `CategoricalMarket::calibration_report` |
| Label-free peer-prediction truth serums for large and small ($N \ge 3$) judge councils | `score_bts`, `score_rbts` |
| Deterministic binary snapshots (headers `BB02` and `BC03`) and Python `pickle` support | `Market::to_bytes`, `Market::from_bytes`, `CategoricalMarket::to_bytes`, `CategoricalMarket::from_bytes` |
| Python `abi3` bindings with full `.pyi` type stubs | `crates/brierbook-py` |

| Out of scope | Notes |
| :--- | :--- |
| Calling LLM judges, prompt formatting, or rubric generation | Judge probability forecasts and settled ground-truth labels are caller-supplied inputs |
| Real-money order matching, continuous limit order books, or custody | Bankrolls are internal epistemic reputation weights updated on settlement |
| Inspecting or escalating actions once a posterior is produced | Pair `Consensus.p_market` with [`chow`](https://github.com/david-engelmann/chow) to route noisy verification tiers |

## Related Repos

- [`chow`](https://github.com/david-engelmann/chow) routes `brierbook`'s calibrated posteriors across costly verification tiers and randomized spot audits.
- [`wald`](https://github.com/david-engelmann/wald) runs anytime-valid sequential e-processes and drift detectors over judge accuracy streams.
- [`kamenica`](https://github.com/david-engelmann/kamenica) audits selective disclosure and sycophancy in upstream agent reports.
- [`harsanyi`](https://github.com/david-engelmann/harsanyi) attributes marginal pipeline welfare across subagents and judges.
- [`scalepan`](https://github.com/david-engelmann/scalepan) benchmarks `brierbook` head-to-head against majority vote, equal weighting, Dawid-Skene EM, and extremized pools (`Q1`, `Q5`).

## Docs

- [docs/README.md](./docs/README.md) is the docs index.
- [docs/results.md](./docs/results.md) gives the problem, the mechanism and the measured results on one page, with the command behind each number.
- [docs/api.md](./docs/api.md) covers every public type, method, parameter default, result field, and error condition.
- [docs/how-it-works.md](./docs/how-it-works.md) works the quickstart weights, effective judge count, consensus and truth serum scores by hand.
- [examples/README.md](./examples/README.md) lists the examples and what each one shows.
- [CHANGELOG.md](./CHANGELOG.md) lists changes by release (`0.1.0` through `0.4.0`).
- [CONTRIBUTING.md](./CONTRIBUTING.md) lists the local Rust and Python checks.
- [SECURITY.md](./SECURITY.md) covers reporting a vulnerability.

---

## Why `brierbook` Exists

Condorcet's Jury Theorem assumes voters make **independent** errors. Multi-agent LLM judge councils violate that assumption constantly: three prompt variants or fine-tunes from overlapping pretraining corpora share systematic blind spots ($\hat{\rho} \to 0.99$) and routinely outvote a single calibrated verifier 3-to-1 under `majority_vote` or equal averaging.

Named after Glenn **Brier**'s (1950) strictly proper scoring rule and Robin Hanson's **LMSR** market orderbook, `brierbook` tracks online empirical-Bayes shrunk residual correlations across settled markets, collapses correlated clone weights ($N_{\text{eff}}$), compounds calibrated judges' bankrolls via strictly proper Brier/Log settlement, and provides Dražen Prelec's (2004) **Bayesian Truth Serum** (`score_bts`) and Witkowski & Parkes's (2012) **Robust BTS** (`score_rbts`) to surface "surprisingly common" minority expert answers when ground truth is unavailable.

![brierbook council against majority vote and equal weighting](./assets/money-shot.svg)

---

## Live Terminal Session

![brierbook live terminal session](./assets/demo.svg)

This image is the benchmark's real output. [`docs/demo/capture.py`](./docs/demo/capture.py) runs the command and draws what it prints, so the image can be refreshed after a change. With the virtual environment from the Python install below active, run:

```sh
python docs/demo/capture.py --out assets/demo.svg --title "brierbook 5-judge council benchmark" --shown-command "python benchmarks/bench_council_vs_majority.py" -- python benchmarks/bench_council_vs_majority.py
```

---

## Installation

The `brierbook` crate and the `brierbook` Python package are not published on crates.io or PyPI yet. Install from the repository instead.

### Rust (from git, zero Python dependencies)

```bash
cargo add brierbook --git https://github.com/david-engelmann/brierbook
```

### Python (build from a clone)

```bash
git clone https://github.com/david-engelmann/brierbook
cd brierbook
python3 -m venv .venv
source .venv/bin/activate
pip install maturin
maturin develop --release --manifest-path crates/brierbook-py/Cargo.toml
```

The bindings compile as `abi3` wheels targeting Python 3.9 and newer.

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

### Multi-Class `CategoricalMarket` (v0.3.0+)

```python
from brierbook import CategoricalMarket

cm = CategoricalMarket(["cal", "clone_1", "clone_2"], n_outcomes=3, use_cholesky=True)
q = cm.quote("triage_42", {
    "cal": [0.8, 0.1, 0.1],
    "clone_1": [0.1, 0.8, 0.1],
    "clone_2": [0.1, 0.8, 0.1],
})
print([round(p, 4) for p in q.probs], q.effective_n)
report = cm.settle("triage_42", 0)
print({k: round(v, 2) for k, v in report.scores.items()}, {k: round(v, 2) for k, v in report.bankrolls.items()})
```

Output:

```text
[0.2857, 0.5714, 0.1429] 3.0
{'cal': -0.03, 'clone_1': -0.73, 'clone_2': -0.73} {'cal': 112.37, 'clone_1': 94.33, 'clone_2': 94.33}
```

With no settled history yet, every judge counts fully (`effective_n` is 3.0) and the clones pull the consensus toward class 1. After the outcome settles as class 0, the clones lose bankroll and the calibrated judge gains.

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

### Calibration Reports and Centered Categorical Correlation (v0.4.0)

`calibration_report(judge_id)` on both `Market` and `CategoricalMarket` returns a `CalibrationReport`: ten equal-width reliability bins over the judge's settled forecasts (per bin: `count`, `mean_forecast`, `observed_frequency`), total `observations`, and expected / maximum calibration errors (`ece`, `mce`). Binary `Market` records one observation per settled market; `CategoricalMarket` records one per class (stated class probability vs. class indicator).

```python
from brierbook import Market

market = Market(judges=["llm_a", "fast_cal"])
for m in range(20):
    y = m % 2
    market.quote(f"m_{m}", {"llm_a": 0.9, "fast_cal": 0.8 if y else 0.2})
    market.settle(f"m_{m}", y)

rep = market.calibration_report("llm_a")
print(int(rep.observations), f"ece={rep.ece:.2f}", f"mce={rep.mce:.2f}")
for b in rep.bins:
    if b.count:
        print(f"bin {b.lower:.1f} to {b.upper:.1f}: count={int(b.count)} mean_forecast={b.mean_forecast:.2f} observed={b.observed_frequency:.2f}")
```

Output:

```text
20 ece=0.40 mce=0.40
bin 0.9 to 1.0: count=20 mean_forecast=0.90 observed=0.50
```

`llm_a` says 0.9 every time but is right only half the time, so all 20 forecasts land in the top bin with an observed frequency of 0.50 and a calibration error of 0.40.

```rust
let rep = market.calibration_report("llm_a")?;
assert_eq!(rep.bins.len(), 10);
println!("ece={} mce={} n={}", rep.ece, rep.mce, rep.observations);
```

> [!NOTE]
> Categorical residual correlation uses the same centered Welford estimator as binary `Market`, applied componentwise to per-class residual vectors with running vector means per judge pair. A shared static bias no longer reads as error correlation, and at $K = 2$ `CategoricalMarket::residual_correlation` agrees with binary `Market::residual_correlation` to $10^{-12}$.

---

## Architecture & Aggregation Pipeline

```mermaid
flowchart LR
    P["Judge Forecasts p_i ∈ [0, 1]<br/>+ Active Bankrolls B_i"] --> CORR["Shrunk Residual Correlation Matrix<br/>ρ̂_ij = (n_ij / (n_ij + κ)) corr(r_i, r_j)"]
    CORR --> DISC["Correlation-Discounted Weights<br/>w_i = B_i / (1 + γ Σ max(0, ρ̂_ij))"]
    DISC --> LMSR["Log-Odds LMSR Equilibrium<br/>p_market = σ(a · Σ w_i logit(p_i) / Σ w_i)"]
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

When `use_cholesky=True`, `brierbook` instead solves the precision system $\Sigma_{\text{pos}} \tilde{w} = \mathbf{1}$ via Cholesky factorization (with automatic diagonal jitter fallback) so blocks of redundant clones collapse to unit collective precision before multiplying by bankroll $B_i$. Clipping forecasts to $[\epsilon, 1 - \epsilon]$ ($\epsilon = 10^{-6}$) with optional log-odds extremization $a > 0$:

$$\theta^* = a \cdot \frac{\sum_{i \in A} w_i \operatorname{logit}(p_i)}{\sum_{i \in A} w_i}, \qquad p_{\text{market}} = \sigma(\theta^*), \qquad C(q) = b \ln\!\big(e^{q_1/b} + e^{q_0/b}\big)$$

Upon `settle(market_id, y)`, each judge receives strictly proper score $s_i = -(p_i - y)^2$ (`"brier"`) or $s_i = y\ln p_i + (1-y)\ln(1-p_i)$ (`"log"`), updating wealth via $B_i \leftarrow \max\!\big(B_{\text{floor}},\, B_i \exp(\eta(s_i - \bar{s}))\big)$.

### 2. Prelec (2004) Bayesian Truth Serum (`score_bts`) and Witkowski and Parkes Robust BTS (`score_rbts`)

For $N$ judges endorsing discrete option $c_r \in \{0, \dots, K-1\}$ with peer predictions $y^r \in \Delta^{K-1}$:

$$\bar{x}_k = \frac{\#\{r : c_r = k\} + \epsilon}{N + K\epsilon}, \qquad \tilde{y}_k = \exp\!\left(\frac{1}{N}\sum_{r=1}^N \ln y^r_k\right), \qquad \bar{y}_k = \frac{\tilde{y}_k}{\sum_j \tilde{y}_j}$$

$$S^r = \ln\!\left(\frac{\bar{x}_{c_r}}{\bar{y}_{c_r}}\right) + \sum_{k=0}^{K-1} \bar{x}_k \ln\!\left(\frac{y^r_k}{\bar{x}_k}\right)$$

For small councils ($N \ge 3$), `score_rbts` pairs each agent $i$ with peer reference $j = (i + 1) \bmod N$ and peer predictor $k = (i + 2) \bmod N$, scoring predictions with a strictly proper quadratic rule against reference reports without large-sample asymptotic assumptions.

---

## API Reference

| Type / Function | Signature | Description |
| :--- | :--- | :--- |
| `Market` | `(judges, initial_bankroll=100.0, liquidity_b=50.0, kelly_fraction=0.25, corr_penalty=1.0, shrinkage_k=10.0, bankroll_floor=1.0, scoring_rule="brier", forgetting_factor=1.0, extremization=1.0, use_cholesky=False, max_settled_history=100000)` | Persistent multi-judge binary LMSR market with row-sum or Cholesky correlation discounting, EWMA forgetting, and `to_bytes` / `from_bytes` / `pickle` snapshots. |
| `market.quote` / `submit_forecast` | `(market_id, predictions \| judge_id, probability) -> Consensus` | Batch or incremental consensus (`p_market`, `effective_n`, `weights`, `entropy`, `lmsr_cost`). |
| `market.settle` | `(market_id, outcome) -> SettlementReport` | Settles binary outcome `0`/`1`, updating bankrolls, calibration bins, and shrunk residual correlations. |
| `market.judge_stats` / `residual_correlation` | `() -> dict[str, JudgeStats]` / `(judge_a, judge_b) -> float` | Per-judge `bankroll`, `markets_settled`, `cumulative_score`, `mean_brier_loss`, `effective_weight`, and shrunk pairwise residual correlation. |
| `market.calibration_report` | `(judge_id) -> CalibrationReport` | Ten equal-width reliability bins (`count`, `mean_forecast`, `observed_frequency`) plus `observations`, `ece`, and `mce`. |
| `CategoricalMarket` | `(judges, n_outcomes, initial_bankroll=100.0, ..., use_cholesky=False, max_settled_history=100000)` | Multi-class $K$-outcome simplex ($\Delta^{K-1}$) LMSR market with centered residual correlation (`to_bytes` / `from_bytes` / `pickle`). |
| `cm.quote` / `submit_forecast` / `settle` | `(...) -> CategoricalConsensus \| CategoricalSettlement` | Simplex consensus (`probs`, `effective_n`, `weights`, `entropy`, `lmsr_cost`) and multi-class Brier/Log Kelly settlement. |
| `cm.calibration_report` | `(judge_id) -> CalibrationReport` | Per-class pooled reliability bins and `ece`/`mce` over settled multi-class forecasts. |
| `score_bts` / `score_rbts` | `(reports, peer_predictions) -> BtsResult` | Prelec (2004) BTS ($N \ge 2$) and Witkowski & Parkes (2012) small-council Robust BTS ($N \ge 3$). |

---

## Benchmark: 5-Judge Council Under Shared Blind Spots

Reproduce locally with `python benchmarks/bench_council_vs_majority.py`:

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
> **Library time:** median **11.20 ms** (IQR 6.34 to 48.20 ms) over 5 runs · wall time 83.40 ms · AMD EPYC 9D25 (shared VM) · rustc 1.91.1 · Python 3.12.3 · outcome lines verified identical across all runs · [raw results](./benchmarks/results/latest.json)
<!-- bench-provenance:end -->

---

## The Agent Economics Suite

Each library implements one mechanism for one decision an autonomous agent system makes repeatedly.

| Library | Mechanism |
| :--- | :--- |
| [`chow`](https://github.com/david-engelmann/chow) | Costly state verification, Bellman cascades, and spot-audit scheduling |
| [`wald`](https://github.com/david-engelmann/wald) | Anytime-valid betting e-processes, confidence sequences, and drift detectors |
| **`brierbook`** *(this repo)* | Correlation-discounted judge markets, calibration reports, and Bayesian Truth Serum |
| [`kantor`](https://github.com/david-engelmann/kantor) | Shadow-priced, dependency-closed context compilation and submodular overlap discounting |
| [`deror`](https://github.com/david-engelmann/deror) | Non-monetary karma clearinghouse, matching, advance locks, and deadlock netting |
| [`pigou`](https://github.com/david-engelmann/pigou) | Multi-resource congestion tolls, per-tenant budget caps, and queue admission pricing |
| [`weitzman`](https://github.com/david-engelmann/weitzman) | Pandora's Box reservation prices, conjugate prior updates, and sequential search |
| [`harsanyi`](https://github.com/david-engelmann/harsanyi) | Counterfactual DAG Shapley credit attribution, Owen sampling, and step pruning |
| [`vickrey`](https://github.com/david-engelmann/vickrey) | Second-score procurement auctions, optimal reserve scores, VCG, and escrows |
| [`kamenica`](https://github.com/david-engelmann/kamenica) | Rational-inattention channel frontier compression and persuasion auditing |
| [`walras`](https://github.com/david-engelmann/walras) | Fisher, CES, and Arrow-Debreu general equilibrium clearing with KKT certificates |
| [`scalepan`](https://github.com/david-engelmann/scalepan) | Pre-registered benchmarks comparing each mechanism against strong baselines |

---

## License

MIT License. Copyright (c) 2026 David Engelmann. See [LICENSE](./LICENSE).
