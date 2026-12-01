"""Reproducible 5-judge council aggregation benchmark for `brierbook`.

Simulates 600 binary verification trials with a 5-judge council:
  - 3 strongly correlated LLM judges (`llm_a`, `llm_b`, `llm_c`) that share a
    recurring blind spot (confidently wrong on 35% of cases),
  - 1 calibrated fast probabilistic judge (`fast_cal`),
  - 1 high-precision deterministic signal (`det_signal`).

Compares `brierbook` (correlation-discounted LMSR + online proper-scoring bankrolls)
against Majority Vote and Equal-Weight Average on Brier score, log loss, and accuracy.
"""

from __future__ import annotations

import math
import time
from brierbook import Market


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def uniform(seed: int) -> float:
    return (splitmix64(seed) >> 11) / float(1 << 53)


def clip(p: float, eps: float = 1e-6) -> float:
    return max(eps, min(1.0 - eps, p))


def brier_loss(p: float, y: int) -> float:
    return (p - float(y)) ** 2


def log_loss(p: float, y: int) -> float:
    pc = clip(p)
    return -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))


def main() -> None:
    t_wall0 = time.perf_counter()
    judges = ["llm_a", "llm_b", "llm_c", "fast_cal", "det_signal"]
    t_lib = time.perf_counter()
    market = Market(
        judges=judges,
        initial_bankroll=100.0,
        liquidity_b=50.0,
        kelly_fraction=0.12,
        corr_penalty=1.5,
        shrinkage_k=6.0,
        bankroll_floor=5.0,
        scoring_rule="brier",
    )
    lib_s = time.perf_counter() - t_lib

    n_trials = 600
    bb_brier = 0.0
    bb_logloss = 0.0
    bb_correct = 0

    eq_brier = 0.0
    eq_logloss = 0.0
    eq_correct = 0

    maj_brier = 0.0
    maj_logloss = 0.0
    maj_correct = 0

    last_neff = 0.0

    for t in range(n_trials):
        # Latent ground truth probability p_true in [0.08, 0.92]
        p_true = 0.08 + 0.84 * uniform(10_000 + t)
        y = 1 if uniform(20_000 + t) < p_true else 0
        blind_spot = uniform(30_000 + t) < 0.35

        if blind_spot:
            # Shared blind spot across the 3 correlated LLM clones: confidently inverted!
            shared_err = 0.91 if y == 0 else 0.09
            p_a = clip(shared_err + 0.03 * (uniform(40_000 + t) - 0.5))
            p_b = clip(shared_err + 0.03 * (uniform(50_000 + t) - 0.5))
            p_c = clip(shared_err + 0.03 * (uniform(60_000 + t) - 0.5))
        else:
            # Normal regime: correlated LLM judges are moderately accurate
            base = 0.82 if y == 1 else 0.18
            common_jitter = 0.08 * (uniform(45_000 + t) - 0.5)
            p_a = clip(base + common_jitter + 0.02 * (uniform(40_000 + t) - 0.5))
            p_b = clip(base + common_jitter + 0.02 * (uniform(50_000 + t) - 0.5))
            p_c = clip(base + common_jitter + 0.02 * (uniform(60_000 + t) - 0.5))

        # Calibrated fast judge tracks true probability with zero-mean noise
        p_cal = clip(p_true + 0.12 * (uniform(70_000 + t) - 0.5))

        # Deterministic check signal: high reliability when triggered (40% of trials), neutral 0.50 otherwise
        if uniform(80_000 + t) < 0.45:
            p_det = 0.93 if y == 1 else 0.07
        else:
            p_det = 0.50

        preds = {
            "llm_a": p_a,
            "llm_b": p_b,
            "llm_c": p_c,
            "fast_cal": p_cal,
            "det_signal": p_det,
        }

        mid = f"trial_{t}"
        t_lib = time.perf_counter()
        quote = market.quote(mid, preds)
        last_neff = quote.effective_n
        p_bb = quote.p_market
        market.settle(mid, y)
        lib_s += time.perf_counter() - t_lib

        # Equal-weight arithmetic average
        p_eq = sum(preds.values()) / len(preds)

        # Majority vote fraction (hard votes >= 0.5, smoothed slightly for log-loss evaluation)
        votes = sum(1 for v in preds.values() if v >= 0.5)
        maj_hard = 1 if votes >= 3 else 0
        p_maj_prob = clip(votes / len(preds), 0.05)

        bb_brier += brier_loss(p_bb, y)
        bb_logloss += log_loss(p_bb, y)
        bb_correct += int((p_bb >= 0.5) == (y == 1))

        eq_brier += brier_loss(p_eq, y)
        eq_logloss += log_loss(p_eq, y)
        eq_correct += int((p_eq >= 0.5) == (y == 1))

        maj_brier += brier_loss(float(maj_hard), y)
        maj_logloss += log_loss(p_maj_prob, y)
        maj_correct += int(maj_hard == y)

    t_lib = time.perf_counter()
    stats = market.judge_stats()
    corr_ab = market.residual_correlation("llm_a", "llm_b")
    cal_reports = {j: market.calibration_report(j) for j in judges}
    lib_s += time.perf_counter() - t_lib

    elapsed_ms = lib_s * 1000.0
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0

    print("brierbook 5-Judge Council Benchmark (600 trials, 3 correlated blind-spot judges + 2 independent)")
    print(f"Runtime: {elapsed_ms:.2f} ms | Final N_eff: {last_neff:.2f} | Learned rho(llm_a, llm_b): {corr_ab:.3f}")
    print(f"Wall time: {wall_ms:.2f} ms (incl. baselines & data generation)")
    print("-" * 74)
    print(f"{'Aggregator':<26} {'Mean Brier':>14} {'Mean LogLoss':>15} {'Accuracy':>14}")
    print("-" * 74)
    print(
        f"{'brierbook (corr-LMSR)':<26} "
        f"{bb_brier / n_trials:>14.4f} "
        f"{bb_logloss / n_trials:>15.4f} "
        f"{100.0 * bb_correct / n_trials:>13.2f}%"
    )
    print(
        f"{'Equal-weight average':<26} "
        f"{eq_brier / n_trials:>14.4f} "
        f"{eq_logloss / n_trials:>15.4f} "
        f"{100.0 * eq_correct / n_trials:>13.2f}%"
    )
    print(
        f"{'Majority vote':<26} "
        f"{maj_brier / n_trials:>14.4f} "
        f"{maj_logloss / n_trials:>15.4f} "
        f"{100.0 * maj_correct / n_trials:>13.2f}%"
    )
    print("-" * 74)
    bankroll_str = ", ".join(f"{k}={v.bankroll:.1f}" for k, v in stats.items())
    print(f"Final bankrolls: {bankroll_str}")
    print("Calibration (10-bin reliability over settled forecasts):")
    for j in judges:
        rep = cal_reports[j]
        print(
            f"  {j:<12} ECE {rep.ece:.4f}  MCE {rep.mce:.4f}  "
            f"({int(rep.observations)} obs)"
        )


if __name__ == "__main__":
    main()
