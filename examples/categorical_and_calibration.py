"""Discount two cloned judges on a three-class question, then read a calibration report.

The two clones always give the same answer and are often wrong together.
The calibrated judge puts 0.8 on the true class. After 30 settled
questions the clones' errors are highly correlated, so on a new question
where they disagree with the calibrated judge, their combined weight is
small. `calibration_report` then bins each judge's settled forecasts and
reports expected and maximum calibration error.
"""

from __future__ import annotations

from brierbook import CategoricalMarket


def one_hot_ish(cls: int, p: float) -> list[float]:
    rest = (1.0 - p) / 2.0
    return [p if k == cls else rest for k in range(3)]


def main() -> None:
    cm = CategoricalMarket(["cal", "clone_1", "clone_2"], n_outcomes=3)
    fresh = cm.quote("fresh", {"cal": one_hot_ish(0, 0.8), "clone_1": one_hot_ish(1, 0.8), "clone_2": one_hot_ish(1, 0.8)})
    print(f"before any settlement: probs {[round(p, 3) for p in fresh.probs]}, effective_n {fresh.effective_n:.3f}")

    for m in range(30):
        truth = m % 3
        clone_guess = truth if m % 2 == 0 else (truth + 1) % 3
        cm.quote(f"q_{m}", {
            "cal": one_hot_ish(truth, 0.8),
            "clone_1": one_hot_ish(clone_guess, 0.8),
            "clone_2": one_hot_ish(clone_guess, 0.8),
        })
        cm.settle(f"q_{m}", truth)

    probe = cm.quote("probe", {"cal": one_hot_ish(0, 0.8), "clone_1": one_hot_ish(1, 0.8), "clone_2": one_hot_ish(1, 0.8)})
    print(f"after 30 settled questions: probs {[round(p, 3) for p in probe.probs]}, effective_n {probe.effective_n:.3f}")
    print("weights", {k: round(v, 3) for k, v in sorted(probe.weights.items())})

    for judge in ["cal", "clone_1"]:
        rep = cm.calibration_report(judge)
        print(f"{judge}: {int(rep.observations)} observations, ECE {rep.ece:.3f}, MCE {rep.mce:.3f}")


if __name__ == "__main__":
    main()
