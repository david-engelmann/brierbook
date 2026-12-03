"""Save a trained market, restore it, and check the copy behaves the same.

A market learns bankrolls and residual correlations as questions settle. This
example settles the quickstart's 24 questions, saves the market with
`to_bytes` and with `pickle`, restores both copies, and then quotes and
settles one more question on all three markets.
"""

from __future__ import annotations

import pickle

from brierbook import Market


def train() -> Market:
    market = Market(
        judges=["clone_a", "clone_b", "calibrated"],
        kelly_fraction=0.25,
        corr_penalty=1.2,
        shrinkage_k=4.0,
    )
    for m in range(24):
        y = 1 if m % 2 == 0 else 0
        p_clone = 0.92 if m % 3 == 0 else 0.10
        market.quote(f"m_{m}", {"clone_a": p_clone, "clone_b": p_clone, "calibrated": 0.88 if y else 0.12})
        market.settle(f"m_{m}", y)
    return market


def main() -> None:
    original = train()
    data = original.to_bytes()
    from_bytes = Market.from_bytes(data)
    from_pickle = pickle.loads(pickle.dumps(original))
    print(f"snapshot size: {len(data)} bytes")

    probe = {"clone_a": 0.90, "clone_b": 0.90, "calibrated": 0.15}
    for name, market in (("original", original), ("from_bytes", from_bytes), ("from_pickle", from_pickle)):
        quote = market.quote("probe", probe)
        report = market.settle("probe", 0)
        bankrolls = {k: round(v, 4) for k, v in report.bankrolls.items()}
        print(f"{name:<11} p_market={quote.p_market:.6f} effective_n={quote.effective_n:.6f} bankrolls={bankrolls}")

    try:
        from_bytes.settle("m_0", 1)
    except ValueError as err:
        print(f"settled ids survive the round trip: {err}")


if __name__ == "__main__":
    main()
