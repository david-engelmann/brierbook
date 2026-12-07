<div align="center">

![brierbook, correlation-discounted LMSR and truth serum](./assets/banner.jpg)

# brierbook

**Combine multiple AI judges while automatically down-weighting identical LLM clones and promoting judges that actually get answers right.**

[![CI](https://github.com/david-engelmann/brierbook/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/brierbook/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B%20(abi3)-3776AB?style=flat-square&logo=python&logoColor=white)](./crates/brierbook-py/pyproject.toml)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-10B981?style=flat-square&logo=rust)](./crates/brierbook/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-F59E0B?style=flat-square)](./LICENSE)

[**The Problem**](#the-problem) · [**Did It Work?**](#did-it-actually-work) · [**Quickstart**](#30-second-quickstart) · [**Docs**](#install--docs)

</div>

---

## The Problem

Put three slightly re-prompted GPT/Claude judges and two independent checkers in a voting panel, and naive majority vote fails whenever the three LLM clones share a blind spot: they outvote truth 3-to-2 every time.

`brierbook` maintains an accuracy track record for every judge, learns pairwise error correlations over time, and collapses correlated clones into their true effective vote count (`1.04` effective votes instead of `3`). It also includes a label-free **Bayesian Truth Serum** (`score_bts`) for cases with no ground truth yet.

## Did It Actually Work?

**Yes, decisively: 82.2% vs 63.0% accuracy (and 0.0053 vs 0.1434 Brier loss under herding in `scalepan`).**

![brierbook accuracy and learned judge bankrolls](./assets/money-shot.svg)

| Aggregator (600 trials, 3 clones + 2 independent) | Brier Error (Lower Better) | Accuracy |
| :--- | :--- | :--- |
| **`brierbook` (correlation-weighted)** | **0.1422** | **82.17%** |
| Equal-weight average | 0.2159 | 63.00% |
| Majority vote | 0.3700 | 63.00% |

**When it helps vs. when it does not:**
- **Confirmed across all seeds & adversarial strategies (`scalepan` Q1/Q5/R3):** Works under truthful reporting (0.0053 vs 0.0651 mean error), clone spam, strategic shading, and adaptive herding (0.0056 vs 0.1434), replicating on 5/5 alternate seeds.
- **What it assumes:** You eventually settle some decisions against true outcomes so the correlation tracker can learn which judges are accurate vs. clones (unless using label-free `score_bts` with peer predictions).

## 30-Second Quickstart

**Rust:**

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

**Python:**

```python
from brierbook import Market, score_bts

market = Market(judges=["llm_a", "llm_b", "llm_c", "fast_cal", "det_signal"], kelly_fraction=0.25, corr_penalty=1.0)
quote = market.quote("pr_482", {"llm_a": 0.88, "llm_b": 0.87, "llm_c": 0.89, "fast_cal": 0.22, "det_signal": 0.10})
print(quote.p_market, quote.effective_n)
market.settle("pr_482", outcome=0)
```

<details>
<summary>Terminal session recording</summary>

![brierbook live terminal session](./assets/demo.svg)

</details>

## Install & Docs

**Rust** (`crates/brierbook`):

```toml
[dependencies]
brierbook = { git = "https://github.com/david-engelmann/brierbook" }
```

**Python 3.9+** (`crates/brierbook-py`):

```sh
python3 -m venv .venv
./.venv/bin/pip install maturin
./.venv/bin/maturin develop --release --manifest-path crates/brierbook-py/Cargo.toml
```

**Documentation:**
- [How it works](./docs/how-it-works.md): How bankrolls and clone correlation updates work step by step
- [Math spec](./docs/math.md): Welford co-moment shrinkage, proper scoring rules, and BTS
- [API reference](./docs/api.md): Full Market and score_bts Rust & Python API
- [Results & benchmark JSON](./docs/results.md): Full calibration reliability tables and trial logs

## The Agent Economics Suite

| Library | What it does |
| :--- | :--- |
| [`chow`](https://github.com/david-engelmann/chow) | Route each agent action to the cheapest check that pays for itself |
| [`wald`](https://github.com/david-engelmann/wald) | Stop eval runs early without inflating false alarms |
| **`brierbook`** *(this repo)* | Combine multiple AI judges while down-weighting correlated clones |
| [`kantor`](https://github.com/david-engelmann/kantor) | Pack the highest-value context into a token budget while cutting duplicates and broken deps |
| [`deror`](https://github.com/david-engelmann/deror) | Share scarce locks across agents without starvation or circular deadlocks |
| [`pigou`](https://github.com/david-engelmann/pigou) | Prioritize high-value agent requests during traffic spikes to stop 429 retry storms |
| [`weitzman`](https://github.com/david-engelmann/weitzman) | Order expensive model/tool calls and stop once you have a good-enough answer |
| [`harsanyi`](https://github.com/david-engelmann/harsanyi) | Measure which workflow steps actually earn their cost and prune deadweight |
| [`vickrey`](https://github.com/david-engelmann/vickrey) | Pick subagent contractors using second-score auctions and anti-shirking escrows |
| [`kamenica`](https://github.com/david-engelmann/kamenica) | Compress noisy telemetry into compact signals and audit framing bias |
| [`walras`](https://github.com/david-engelmann/walras) | Balance shared GPU, context, and reviewer budgets across competing agent teams |
| [`scalepan`](https://github.com/david-engelmann/scalepan) | Pre-registered benchmark suite showing where each library beats simple baselines and where it does not |

## License

MIT. Copyright (c) 2026 David Engelmann. See [LICENSE](./LICENSE).
