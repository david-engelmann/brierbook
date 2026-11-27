from __future__ import annotations

import math
import pytest

import brierbook
from brierbook import Market, score_bts


def test_sybil_clone_resistance_and_effective_n() -> None:
    clones = [f"clone_{i}" for i in range(8)]
    judges = ["calibrated", *clones]

    # Set kelly_fraction=0.0 first to test pure correlation discounting with equal bankrolls.
    market = Market(
        judges=judges,
        initial_bankroll=100.0,
        liquidity_b=50.0,
        kelly_fraction=0.0,
        corr_penalty=1.0,
        shrinkage_k=3.0,
        scoring_rule="brier",
    )

    # Initially, before any settled markets, residual correlations are 0 so effective_n == 9.
    c0 = market.quote("init", {"calibrated": 0.5, **{c: 0.5 for c in clones}})
    assert math.isclose(c0.effective_n, 9.0, rel_tol=1e-9)
    market.settle("init", 1)

    for m in range(60):
        mode = m % 4
        if mode == 0:
            y, p_cal, p_clone = 1, 0.98, 0.08
        elif mode == 1:
            y, p_cal, p_clone = 1, 0.62, 0.95
        elif mode == 2:
            y, p_cal, p_clone = 0, 0.02, 0.92
        else:
            y, p_cal, p_clone = 0, 0.38, 0.05
        preds = {"calibrated": p_cal, **{c: p_clone for c in clones}}
        mid = f"hist_{m}"
        market.quote(mid, preds)
        market.settle(mid, y)

    # Probe disagreement: calibrated says 0.12, all 8 clones say 0.88
    probe = market.quote("probe", {"calibrated": 0.12, **{c: 0.88 for c in clones}})
    assert probe.effective_n < 1.50
    # Equal-weight log-odds average of 1x0.12 + 8x0.88 gives 0.8254; correlation discounting pulls p_market down to ~0.66
    equal_logit = (math.log(0.12 / 0.88) + 8.0 * math.log(0.88 / 0.12)) / 9.0
    equal_prob = 1.0 / (1.0 + math.exp(-equal_logit))
    assert probe.p_market < equal_prob - 0.15
    assert probe.weights["calibrated"] > 3.0 * probe.weights["clone_0"]
    assert math.isclose(sum(probe.weights.values()), 1.0, rel_tol=1e-12)

    # With default proper-scoring bankroll settlement (kelly_fraction=0.25), calibrated completely outweighs all 8 clones.
    full_market = Market(judges=judges, kelly_fraction=0.25, shrinkage_k=3.0)
    for m in range(60):
        mode = m % 4
        if mode == 0:
            y, p_cal, p_clone = 1, 0.98, 0.08
        elif mode == 1:
            y, p_cal, p_clone = 1, 0.62, 0.95
        elif mode == 2:
            y, p_cal, p_clone = 0, 0.02, 0.92
        else:
            y, p_cal, p_clone = 0, 0.38, 0.05
        mid = f"full_{m}"
        full_market.quote(mid, {"calibrated": p_cal, **{c: p_clone for c in clones}})
        full_market.settle(mid, y)
    full_probe = full_market.quote("full_probe", {"calibrated": 0.12, **{c: 0.88 for c in clones}})
    assert full_probe.p_market < 0.25


@pytest.mark.parametrize("rule", ["brier", "log"])
def test_calibrated_judge_strictly_out_earns_overconfident(rule: str) -> None:
    market = Market(
        judges=["calibrated", "overconfident", "noisy"],
        initial_bankroll=100.0,
        liquidity_b=50.0,
        kelly_fraction=0.30,
        corr_penalty=1.0,
        shrinkage_k=10.0,
        scoring_rule=rule,  # type: ignore[arg-type]
    )

    # True event rate is 0.60 across 240 deterministic trials
    for m in range(240):
        y = 1 if ((m * 7) % 10 < 6) else 0
        preds = {
            "calibrated": 0.60,
            "overconfident": 0.97,
            "noisy": 0.15 if (m % 2 == 0) else 0.85,
        }
        mid = f"m_{m}"
        market.quote(mid, preds)
        rep = market.settle(mid, y)
        assert rep.outcome == y

    stats = market.judge_stats()
    assert stats["calibrated"].bankroll > stats["overconfident"].bankroll * 2.0
    assert stats["calibrated"].bankroll > stats["noisy"].bankroll * 1.5
    assert stats["calibrated"].mean_brier_loss < stats["overconfident"].mean_brier_loss


def test_bts_surprisingly_common_minority_wins() -> None:
    # 3-option question:
    # 7 majority respondents pick option 0 and expect [0.85, 0.10, 0.05]
    # 1 noisy respondent picks option 1 and expects [0.70, 0.25, 0.05]
    # 2 domain experts pick option 2 ("surprisingly common": 20% actual vs ~5% expected)
    # and accurately predict empirical distribution [0.70, 0.10, 0.20].
    reports = [0] * 7 + [1] + [2, 2]
    peer_predictions = (
        [[0.85, 0.10, 0.05]] * 7
        + [[0.70, 0.25, 0.05]]
        + [[0.70, 0.10, 0.20]] * 2
    )

    res = score_bts(reports, peer_predictions)
    assert res.winning_option == 2
    assert res.option_scores[2] > res.option_scores[0]
    assert res.option_scores[2] > res.option_scores[1]
    assert res.judge_scores[-1] > res.judge_scores[0]


def test_validation_errors_mapped_to_value_error() -> None:
    with pytest.raises(ValueError):
        Market([])
    with pytest.raises(ValueError):
        Market(["a", "a"])
    with pytest.raises(ValueError):
        Market(["a"], initial_bankroll=0.0)
    with pytest.raises(ValueError):
        Market(["a"], bankroll_floor=200.0, initial_bankroll=100.0)
    with pytest.raises(ValueError):
        Market(["a"], scoring_rule="spherical")  # type: ignore[arg-type]

    m = Market(["a", "b"])
    with pytest.raises(ValueError):
        m.quote("m1", {})
    with pytest.raises(ValueError):
        m.quote("m1", {"unknown": 0.5})
    for bad_p in [-0.01, 1.01, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            m.quote("m1", {"a": bad_p})

    m.quote("m1", {"a": 0.4, "b": 0.7})
    with pytest.raises(ValueError):
        m.settle("m1", 2)
    m.settle("m1", 1)
    with pytest.raises(ValueError):
        m.settle("m1", 1)  # already settled
    with pytest.raises(ValueError):
        m.quote("m1", {"a": 0.5})  # already settled

    # BTS validation
    with pytest.raises(ValueError):
        score_bts([0], [[0.5, 0.5]])  # fewer than 2 judges
    with pytest.raises(ValueError):
        score_bts([0, 2], [[0.5, 0.5], [0.5, 0.5]])  # report >= K
    with pytest.raises(ValueError):
        score_bts([0, 1], [[0.7, 0.7], [0.5, 0.5]])  # does not sum to 1


def test_extreme_probability_clipping_partial_participation_and_symmetry() -> None:
    market = Market(["j1", "j2", "j3"], scoring_rule="log", shrinkage_k=2.0)
    # Exact 0.0 and 1.0 probabilities are safely clipped to [1e-6, 1 - 1e-6] without NaN/Inf
    q1 = market.quote("m_ext", {"j1": 0.0, "j2": 1.0})
    assert math.isfinite(q1.p_market) and math.isfinite(q1.lmsr_cost)
    rep = market.settle("m_ext", True)
    assert math.isfinite(rep.market_log_loss)
    assert market.judge_stats()["j3"].markets_settled == 0

    for idx in range(10):
        mid = f"sym_{idx}"
        market.quote(mid, {"j1": 0.8, "j2": 0.2, "j3": 0.75})
        market.settle(mid, idx % 2)

    assert math.isclose(market.residual_correlation("j1", "j1"), 1.0)
    assert math.isclose(
        market.residual_correlation("j1", "j3"),
        market.residual_correlation("j3", "j1"),
        rel_tol=0.0,
        abs_tol=1e-15,
    )


def test_public_exports() -> None:
    assert set(brierbook.__all__) == {
        "BtsResult",
        "Consensus",
        "JudgeStats",
        "Market",
        "SettlementReport",
        "score_bts",
    }
