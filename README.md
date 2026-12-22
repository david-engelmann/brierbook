<div align="center">

![brierbook, combine AI judges while discounting clones](https://raw.githubusercontent.com/david-engelmann/brierbook/main/assets/banner.jpg)

# brierbook

**Aggregate AI judge scores using Brier scoring, correlation discounting, and Bayesian Truth Serum**

[![CI](https://github.com/david-engelmann/brierbook/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/brierbook/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/brierbook?style=flat-square&color=F59E0B)](https://crates.io/crates/brierbook)
[![docs.rs](https://img.shields.io/docsrs/brierbook?style=flat-square)](https://docs.rs/brierbook)
[![PyPI](https://img.shields.io/pypi/v/brierbook?style=flat-square&color=3776AB)](https://pypi.org/project/brierbook/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B%20(abi3)-3776AB?style=flat-square&logo=python&logoColor=white)](https://github.com/david-engelmann/brierbook/blob/main/crates/brierbook-py/pyproject.toml)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-10B981?style=flat-square&logo=rust)](https://github.com/david-engelmann/brierbook/blob/main/crates/brierbook/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-F59E0B?style=flat-square)](https://github.com/david-engelmann/brierbook/blob/main/LICENSE)

[**The Problem**](#the-problem) · [**Did It Work?**](#did-it-actually-work) · [**Quickstart**](#30-second-quickstart) · [**Docs**](#install--docs)

</div>

---

## The Problem

Put three slightly re-prompted GPT/Claude judges and two independent checkers in a voting panel, and naive majority vote fails whenever the three LLM clones share a blind spot: they outvote truth 3-to-2 every time.

`brierbook` maintains an accuracy track record for every judge, learns pairwise error correlations over time, and discounts correlated clones by their measured error correlation while tracking the panel's true effective independent judge count (`effective_n`). It also includes a label-free **Bayesian Truth Serum** (`score_bts`) for cases with no ground truth yet.

## Did It Actually Work?

**Verdict: Loss in original `scalepan` Q1 (`0.0059` vs `0.0045` Follow-the-Leader across `18/18` cells, `-----`), and Tie on a fair no-oracle panel (`0.0659` vs `0.0654`, margin `-0.0005`, `++---`). Role: reference / teaching implementation of correlation-discounted proper scoring.**

![brierbook vs follow-the-leader strong baseline](https://raw.githubusercontent.com/david-engelmann/brierbook/main/assets/money-shot.svg)

In the pre-registered [`scalepan` v0.5 audit](https://github.com/david-engelmann/scalepan/blob/main/docs/results.md) (comparing against **Follow-the-Leader** (FTL): pick the single judge with lowest cumulative Brier loss so far, plus accuracy-weighted averaging):

| Benchmark Panel & Baseline | `brierbook` Brier (Lower Better) | Strongest Baseline (FTL) | Margin (FTL - `brierbook`) | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Original Q1 (`det_sig` from true `y`, 18 cells)** | 0.0059 | **0.0045** | **`-0.0015`** (`-0.0022` to `-0.0010`, `-----`) | **Loss** (FTL won 18/18) |
| **No-Oracle Panel (`r=0.12`, 5 seeds)** | 0.0659 | **0.0654** | **`-0.0005`** (`-0.0016` to `+0.0006`, `++---`) | **Tie** |
| **No-Oracle Panel (15 cells, vs unweighted mean)** | **0.0646** | 0.0657 FTL / 0.0927 mean | `-0.0011` vs FTL / `+0.0281` vs mean | **Tie vs FTL** |

**Scenario assumptions & honest takeaways:**
- **Why FTL beat `brierbook` 18/18 in original Q1:** `det_sig` in `scalepan` Q1 was generated almost directly from true label `y` (`0.08` vs `0.94`), so simply trusting the single best judge so far locked onto `det_sig` without market shrinkage lag.
- **On noisy panels without an oracle (`Panel B`):** When no single judge reads `y` directly, `brierbook` beats unweighted averaging (`0.0646` vs `0.0927`), while essentially tying Follow-the-Leader (`0.0646` vs `0.0657`, flipping sign `++---` across seeds).
- **Assumptions:** Online weighting and clone discounting require settled ground-truth outcomes (otherwise use label-free `score_bts` / `score_rbts` with peer predictions).

## 30-Second Quickstart

```sh
pip install brierbook   # Python 3.9+ (prebuilt wheels)
cargo add brierbook   # Rust
```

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

bts = score_bts([0, 0, 1], [[0.9, 0.1], [0.9, 0.1], [0.67, 0.33]])
print("BTS winner:", bts.winning_option)
```

<details>
<summary>Terminal session recording</summary>

![brierbook live terminal session](https://raw.githubusercontent.com/david-engelmann/brierbook/main/assets/demo.svg)

</details>

## Install & Docs

**Rust** (`crates/brierbook`):

```sh
cargo add brierbook
```

Or in `Cargo.toml`:

```toml
[dependencies]
brierbook = "0.4"
```

**Python 3.9+** (`crates/brierbook-py`):

```sh
pip install brierbook
```

Prebuilt wheels for Linux (`x86_64`, `aarch64`), macOS (`x86_64`, `aarch64`), and Windows (`x64`) are also attached to [GitHub Releases](https://github.com/david-engelmann/brierbook/releases/latest). Or build from source:

```sh
python3 -m venv .venv
./.venv/bin/pip install maturin
./.venv/bin/maturin develop --release --manifest-path crates/brierbook-py/Cargo.toml
```

**Documentation:**
- [How it works](https://github.com/david-engelmann/brierbook/blob/main/docs/how-it-works.md): How bankrolls and clone correlation updates work step by step
- [Math spec](https://github.com/david-engelmann/brierbook/blob/main/docs/math.md): Welford co-moment shrinkage, proper scoring rules, and BTS
- [API reference](https://github.com/david-engelmann/brierbook/blob/main/docs/api.md): Full Market and score_bts Rust & Python API
- [Results & benchmark JSON](https://github.com/david-engelmann/brierbook/blob/main/docs/results.md): Full calibration reliability tables and trial logs

## The Agent Economics Suite

| Library | What it does |
| :--- | :--- |
| [`chow`](https://github.com/david-engelmann/chow) | Decide when to trust, verify, or block agent actions using tiered verification thresholds and spot audits |
| [`wald`](https://github.com/david-engelmann/wald) | Early stopping for AI evals and drift monitors using anytime-valid sequential e-processes |
| **`brierbook`** *(this repo)* | Aggregate AI judge scores using Brier scoring, correlation discounting, and Bayesian Truth Serum |
| [`kantor`](https://github.com/david-engelmann/kantor) | Pack high-value chunks into an LLM context budget using shadow pricing, dependency closure, and deduplication |
| [`deror`](https://github.com/david-engelmann/deror) | Schedule shared locks across AI agents using karma credits, stable matching, and deadlock cycle netting |
| [`pigou`](https://github.com/david-engelmann/pigou) | Prevent 429 retry storms across AI agent fleets using priority admission and dynamic congestion pricing |
| [`weitzman`](https://github.com/david-engelmann/weitzman) | Order model and tool calls and stop early using Weitzman's Pandora's Box reservation prices |
| [`harsanyi`](https://github.com/david-engelmann/harsanyi) | Attribute credit and prune deadweight steps in multi-agent DAGs using Shapley values |
| [`vickrey`](https://github.com/david-engelmann/vickrey) | Pick the best agent bid and verify delivery using truthful VCG auctions and refundable deposits |
| [`kamenica`](https://github.com/david-engelmann/kamenica) | Compress agent telemetry and audit misleading summaries using rational inattention and Bayesian persuasion |
| [`walras`](https://github.com/david-engelmann/walras) | Allocate shared GPU, token, and review budgets across agent teams using Fisher market equilibrium |
| [`cambist`](https://github.com/david-engelmann/cambist) | Unified v1.0.0 umbrella crate (`cargo add cambist`, `pip install cambist`), 6-stage `ClearingFloor`, and [live WASM playground](https://david-engelmann.github.io/cambist/) |
| [`scalepan`](https://github.com/david-engelmann/scalepan) | Pre-registered benchmark suite and [static empirical report site](https://david-engelmann.github.io/scalepan/) comparing agent-economics libraries against strong simple baselines on shared random streams |

## License

MIT. Copyright (c) 2026 David Engelmann. See [LICENSE](https://github.com/david-engelmann/brierbook/blob/main/LICENSE).
