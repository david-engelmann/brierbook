# brierbook

Correlation-discounted LMSR forecasting market and Prelec (2004) Bayesian Truth Serum aggregator in pure Rust (`brierbook`) with Python bindings (`PyO3` + `maturin`).

## Mathematical Model

### 1. Correlation-Discounted LMSR Consensus & Proper Settlement

Across settled binary markets $y_m \in \{0, 1\}$, `brierbook` records judge residuals $r_{i,m} = p_{i,m} - y_m$ and shrinks pairwise Pearson correlations across jointly observed markets $n_{ij}$ toward zero:

$$\hat{\rho}_{ij} = \frac{n_{ij}}{n_{ij} + \kappa}\operatorname{corr}(r_i, r_j), \qquad \hat{\rho}_{ii} = 1$$

For active judges $i \in A$ with bankrolls $B_i > 0$ and normalized shares $u_i = B_i / \sum_{k \in A} B_k$:

$$w_i = \frac{B_i}{1 + \gamma \sum_{j \in A, j \ne i} \max(0, \hat{\rho}_{ij})}, \qquad N_{\text{eff}} = \frac{1}{\sum_{i, j \in A} u_i u_j \max(0, \hat{\rho}_{ij})}$$

Clipping forecasts to $[\epsilon, 1 - \epsilon]$ ($\epsilon = 10^{-6}$), the wealth-and-correlation-weighted log-odds LMSR equilibrium is

$$\theta^* = \frac{\sum_{i \in A} w_i \operatorname{logit}(p_i)}{\sum_{i \in A} w_i}, \qquad p_{\text{market}} = \sigma(\theta^*), \qquad C(q) = b \ln(e^{q_1/b} + e^{q_0/b})$$

Upon settlement on $y \in \{0, 1\}$, judges are scored by a strictly proper rule (`"brier"`: $-(p_i - y)^2$; `"log"`: $y\ln p_i + (1-y)\ln(1-p_i)$) and bankrolls update multiplicatively via $B_i \leftarrow \max\!\big(B_{\text{floor}},\, B_i \exp(\eta (s_i - \bar{s}))\big)$.

### 2. Prelec (2004) Bayesian Truth Serum (`score_bts`)

For $N$ judges endorsing discrete option $c_r \in \{0, \dots, K-1\}$ alongside peer predictions $y^r \in \Delta^{K-1}$:

$$\bar{x}_k = \frac{\#\{r : c_r = k\} + \epsilon}{N + K\epsilon}, \qquad \tilde{y}_k = \exp\!\left(\frac{1}{N}\sum_{r=1}^N \ln y^r_k\right), \qquad \bar{y}_k = \frac{\tilde{y}_k}{\sum_j \tilde{y}_j}$$

$$S^r = \underbrace{\ln\!\left(\frac{\bar{x}_{c_r}}{\bar{y}_{c_r}}\right)}_{I^r} + \underbrace{\sum_{k=0}^{K-1} \bar{x}_k \ln\!\left(\frac{y^r_k}{\bar{x}_k}\right)}_{P^r}$$

Options are ranked by mean $S^r$ among judges endorsing each option, recovering "surprisingly common" expert minorities without ground truth.

## Usage

### Rust

```rust
use std::collections::BTreeMap;
use brierbook::{score_bts, Market, ScoringRule};

let judges = vec!["llm_a".into(), "llm_b".into(), "fast_cal".into()];
let mut market = Market::new(judges, 100.0, 50.0, 0.25, 1.0, 10.0, 1.0, ScoringRule::Brier)?;

let preds = BTreeMap::from([
    ("llm_a".into(), 0.85),
    ("llm_b".into(), 0.84),
    ("fast_cal".into(), 0.25),
]);
let consensus = market.quote("m1", &preds)?;
let report = market.settle("m1", 0)?;

let bts = score_bts(&[0, 0, 1], &[vec![0.9, 0.1], vec![0.9, 0.1], vec![0.67, 0.33]])?;
```

### Python

```python
from brierbook import Market, score_bts

market = Market(["llm_a", "llm_b", "fast_cal"], scoring_rule="brier")
consensus = market.quote("m1", {"llm_a": 0.85, "llm_b": 0.84, "fast_cal": 0.25})
report = market.settle("m1", 0)

bts = score_bts([0, 0, 1], [[0.9, 0.1], [0.9, 0.1], [0.67, 0.33]])
```

## Benchmark (`benchmarks/bench_council_vs_majority.py`)

Measured across 600 trials with a 5-judge council (3 strongly correlated judges sharing a blind spot + 1 calibrated fast judge + 1 deterministic signal):

```text
brierbook 5-Judge Council Benchmark (600 trials, 3 correlated blind-spot judges + 2 independent)
Runtime: 373.52 ms | Final N_eff: 1.04 | Learned rho(llm_a, llm_b): 0.990
--------------------------------------------------------------------------
Aggregator                     Mean Brier    Mean LogLoss       Accuracy
--------------------------------------------------------------------------
brierbook (corr-LMSR)              0.1422          0.4369         82.17%
Equal-weight average               0.2159          0.6153         63.00%
Majority vote                      0.3700          0.5988         63.00%
--------------------------------------------------------------------------
Final bankrolls: det_signal=575.4, fast_cal=20.8, llm_a=5.0, llm_b=5.0, llm_c=5.0
```

## License

MIT License — Copyright (c) 2026 David Engelmann.
