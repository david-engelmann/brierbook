"""30-second quickstart for `brierbook`."""

from __future__ import annotations

from brierbook import Market, score_bts


def main() -> None:
    market = Market(
        judges=["clone_a", "clone_b", "calibrated"],
        kelly_fraction=0.25,
        corr_penalty=1.2,
        shrinkage_k=4.0,
        scoring_rule="brier",
    )

    for m in range(24):
        y = 1 if (m % 2 == 0) else 0
        p_cal = 0.88 if y == 1 else 0.12
        p_clone = 0.92 if (m % 3 == 0) else 0.10
        mid = f"m_{m}"
        market.quote(mid, {"clone_a": p_clone, "clone_b": p_clone, "calibrated": p_cal})
        market.settle(mid, y)

    probe = market.quote("probe", {"clone_a": 0.90, "clone_b": 0.90, "calibrated": 0.15})
    print(f"Consensus p_market={probe.p_market:.4f}, effective_n={probe.effective_n:.3f}")
    print("Weights:", {k: round(v, 4) for k, v in probe.weights.items()})

    bts = score_bts(
        reports=[0, 0, 0, 0, 1],
        peer_predictions=[[0.95, 0.05]] * 4 + [[0.80, 0.20]],
    )
    print(f"BTS winning_option={bts.winning_option}, option_scores={[round(s, 4) for s in bts.option_scores]}")


if __name__ == "__main__":
    main()
