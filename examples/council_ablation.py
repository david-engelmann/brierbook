"""Which part of brierbook does the work on the README benchmark council.

This replays the 600 trials of `benchmarks/bench_council_vs_majority.py`
(same seeds, same five judges) through four market configurations:

- the benchmark settings,
- the same settings with the correlation discount turned off (`corr_penalty=0`),
- the same settings with bankroll learning turned off (`kelly_fraction=0`),
- the benchmark settings with Cholesky precision pooling (`use_cholesky=True`).

Each line reports mean Brier loss over the first 50 trials, while bankrolls are
still close to equal, then mean Brier loss, mean log loss and accuracy over all 600.
"""

from __future__ import annotations

import math

from brierbook import Market

JUDGES = ["llm_a", "llm_b", "llm_c", "fast_cal", "det_signal"]
N_TRIALS = 600


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def uniform(seed: int) -> float:
    return (splitmix64(seed) >> 11) / float(1 << 53)


def clip(p: float, eps: float = 1e-6) -> float:
    return max(eps, min(1.0 - eps, p))


def trial(t: int) -> tuple[dict[str, float], int]:
    """The benchmark's trial `t`: five forecasts and the true outcome."""
    p_true = 0.08 + 0.84 * uniform(10_000 + t)
    y = 1 if uniform(20_000 + t) < p_true else 0
    if uniform(30_000 + t) < 0.35:
        shared_err = 0.91 if y == 0 else 0.09
        p_a = clip(shared_err + 0.03 * (uniform(40_000 + t) - 0.5))
        p_b = clip(shared_err + 0.03 * (uniform(50_000 + t) - 0.5))
        p_c = clip(shared_err + 0.03 * (uniform(60_000 + t) - 0.5))
    else:
        base = 0.82 if y == 1 else 0.18
        common_jitter = 0.08 * (uniform(45_000 + t) - 0.5)
        p_a = clip(base + common_jitter + 0.02 * (uniform(40_000 + t) - 0.5))
        p_b = clip(base + common_jitter + 0.02 * (uniform(50_000 + t) - 0.5))
        p_c = clip(base + common_jitter + 0.02 * (uniform(60_000 + t) - 0.5))
    p_cal = clip(p_true + 0.12 * (uniform(70_000 + t) - 0.5))
    p_det = (0.93 if y == 1 else 0.07) if uniform(80_000 + t) < 0.45 else 0.50
    return {"llm_a": p_a, "llm_b": p_b, "llm_c": p_c, "fast_cal": p_cal, "det_signal": p_det}, y


def run(label: str, corr_penalty: float, kelly_fraction: float, use_cholesky: bool) -> None:
    market = Market(
        judges=JUDGES,
        initial_bankroll=100.0,
        liquidity_b=50.0,
        kelly_fraction=kelly_fraction,
        corr_penalty=corr_penalty,
        shrinkage_k=6.0,
        bankroll_floor=5.0,
        scoring_rule="brier",
        use_cholesky=use_cholesky,
    )
    brier = 0.0
    early = 0.0
    logloss = 0.0
    correct = 0
    for t in range(N_TRIALS):
        preds, y = trial(t)
        p = market.quote(f"trial_{t}", preds).p_market
        market.settle(f"trial_{t}", y)
        brier += (p - y) ** 2
        if t < 50:
            early += (p - y) ** 2
        pc = clip(p)
        logloss -= y * math.log(pc) + (1 - y) * math.log(1.0 - pc)
        correct += int((p >= 0.5) == (y == 1))
    print(
        f"{label:<30} first 50 Brier {early / 50:.4f}  all 600 Brier {brier / N_TRIALS:.4f}  "
        f"LogLoss {logloss / N_TRIALS:.4f}  Accuracy {100.0 * correct / N_TRIALS:.2f}%"
    )


def main() -> None:
    run("benchmark settings", 1.5, 0.12, False)
    run("no correlation discount", 0.0, 0.12, False)
    run("no bankroll learning", 1.5, 0.0, False)
    run("benchmark settings, Cholesky", 1.5, 0.12, True)


if __name__ == "__main__":
    main()
