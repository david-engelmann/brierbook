from __future__ import annotations

import math
import pickle
import pytest

import brierbook
from brierbook import Market, score_bts, score_rbts


def test_sybil_clone_resistance_and_effective_n() -> None:
    clones = [f"clone_{i}" for i in range(8)]
    judges = ["calibrated", *clones]

    market = Market(
        judges=judges,
        initial_bankroll=100.0,
        liquidity_b=50.0,
        kelly_fraction=0.0,
        corr_penalty=1.0,
        shrinkage_k=3.0,
        scoring_rule="brier",
    )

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

    probe = market.quote("probe", {"calibrated": 0.12, **{c: 0.88 for c in clones}})
    assert probe.effective_n < 1.50
    equal_logit = (math.log(0.12 / 0.88) + 8.0 * math.log(0.88 / 0.12)) / 9.0
    equal_prob = 1.0 / (1.0 + math.exp(-equal_logit))
    assert probe.p_market < equal_prob - 0.15
    assert probe.weights["calibrated"] > 3.0 * probe.weights["clone_0"]
    assert math.isclose(sum(probe.weights.values()), 1.0, rel_tol=1e-12)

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


def test_bts_and_rbts_surprisingly_common_minority_wins() -> None:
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

    # Small 4-judge council RBTS (Witkowski & Parkes 2012)
    rbts = score_rbts(
        [0, 0, 1, 1],
        [[0.90, 0.10], [0.90, 0.10], [0.75, 0.25], [0.75, 0.25]],
    )
    assert rbts.winning_option == 1
    assert rbts.option_scores[1] > rbts.option_scores[0]


def test_cholesky_ewma_streaming_forecast_lru_and_pickle() -> None:
    m = Market(
        judges=["a", "b", "c"],
        forgetting_factor=0.95,
        extremization=1.25,
        use_cholesky=True,
        max_settled_history=5,
    )
    c1 = m.submit_forecast("stream_1", "a", 0.70)
    assert c1.p_market > 0.70  # extremized above 0.70!
    c2 = m.submit_forecast("stream_1", "b", 0.70)
    assert math.isclose(c2.p_market, c1.p_market, abs_tol=1e-9)
    m.settle("stream_1", 1)

    for idx in range(10):
        mid = f"evict_{idx}"
        m.quote(mid, {"a": 0.6, "b": 0.6, "c": 0.4})
        m.settle(mid, 1)

    # Oldest settled ID 'evict_0' was evicted once history exceeded 5
    m.quote("evict_0", {"a": 0.5})
    restored = pickle.loads(pickle.dumps(m))
    assert math.isclose(
        restored.judge_stats()["a"].bankroll, m.judge_stats()["a"].bankroll, abs_tol=1e-12
    )
    with pytest.raises(ValueError):
        Market.from_bytes(b"corrupt")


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
    with pytest.raises(ValueError):
        Market(["a"], forgetting_factor=0.0)
    with pytest.raises(ValueError):
        Market(["a"], extremization=0.0)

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
        m.settle("m1", 1)
    with pytest.raises(ValueError):
        m.quote("m1", {"a": 0.5})

    with pytest.raises(ValueError):
        score_bts([0], [[0.5, 0.5]])
    with pytest.raises(ValueError):
        score_rbts([0, 1], [[0.5, 0.5], [0.5, 0.5]])  # RBTS needs >= 3 judges
    with pytest.raises(ValueError):
        score_bts([0, 2], [[0.5, 0.5], [0.5, 0.5]])
    with pytest.raises(ValueError):
        score_bts([0, 1], [[0.7, 0.7], [0.5, 0.5]])


def test_extreme_probability_clipping_partial_participation_and_symmetry() -> None:
    market = Market(["j1", "j2", "j3"], scoring_rule="log", shrinkage_k=2.0)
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


def test_categorical_market_simplex_decloning_and_pickle() -> None:
    import pickle

    cm = brierbook.CategoricalMarket(
        ["cal", "clone_1", "clone_2", "clone_3"],
        n_outcomes=3,
        initial_bankroll=100.0,
        shrinkage_k=2.0,
        use_cholesky=True,
    )
    for t in range(24):
        ans = t % 3
        cal_vec = [0.05, 0.05, 0.05]
        cal_vec[ans] = 0.90
        wrong = (ans + 1) % 3
        clone_vec = [0.10, 0.10, 0.10]
        clone_vec[wrong] = 0.80
        cm.quote(
            f"c_{t}",
            {
                "cal": cal_vec,
                "clone_1": clone_vec,
                "clone_2": clone_vec,
                "clone_3": clone_vec,
            },
        )
        cm.settle(f"c_{t}", ans)

    c_quote = cm.quote(
        "probe",
        {
            "cal": [0.80, 0.10, 0.10],
            "clone_1": [0.10, 0.80, 0.10],
            "clone_2": [0.10, 0.80, 0.10],
            "clone_3": [0.10, 0.80, 0.10],
        },
    )
    assert math.isclose(sum(c_quote.probs), 1.0, abs_tol=1e-12)
    assert c_quote.probs[0] > c_quote.probs[1]
    assert c_quote.effective_n < 2.5

    restored = pickle.loads(pickle.dumps(cm))
    assert restored.n_outcomes == 3
    assert math.isclose(
        restored.residual_correlation("clone_1", "clone_2"),
        cm.residual_correlation("clone_1", "clone_2"),
        abs_tol=1e-12,
    )


def test_public_exports() -> None:
    assert set(brierbook.__all__) == {
        "BtsResult",
        "CategoricalConsensus",
        "CategoricalMarket",
        "CategoricalSettlement",
        "Consensus",
        "JudgeStats",
        "Market",
        "SettlementReport",
        "score_bts",
        "score_rbts",
    }


def test_k2_reduction_python() -> None:
    judges = ["j0", "j1", "j2"]
    bin_m = brierbook.Market(judges, 100.0, 10.0, 0.5, 0.0, 0.0, 1.0, "brier")
    cat_m = brierbook.CategoricalMarket(judges, 2, 100.0, 10.0, 0.5, 0.0, 0.0, 1.0, "brier")
    preds = {"j0": 0.7, "j1": 0.4, "j2": 0.55}
    qb = bin_m.quote("m1", preds)
    qc = None
    for j, p in preds.items():
        qc = cat_m.submit_forecast("m1", j, [1 - p, p])
    assert qc is not None
    assert math.isclose(qc.probs[1], qb.p_market, abs_tol=1e-12)
    assert math.isclose(sum(qc.probs), 1.0, abs_tol=1e-12)


def test_bts_unanimous_anchor_python() -> None:
    res = brierbook.score_bts([0, 0, 0], [[0.8, 0.2]] * 3)
    for s in res.judge_scores:
        assert abs(s) <= 0.01
    res_r = brierbook.score_rbts([1, 1, 1, 1], [[0.3, 0.7]] * 4)
    assert all(math.isclose(s, res_r.judge_scores[0], abs_tol=1e-12) for s in res_r.judge_scores)


def test_bankroll_floor_python() -> None:
    m = brierbook.Market(["a", "b"], 50.0, 10.0, 1.0, 0.0, 0.0, 5.0, "brier")
    for t in range(30):
        mid = f"m{t}"
        m.quote(mid, {"a": 0.99, "b": 0.01})
        rep = m.settle(mid, t % 2)
        assert all(b >= 5.0 - 1e-9 for b in rep.bankrolls.values())
        assert math.isclose(
            rep.market_brier_loss, (rep.p_market - float(t % 2)) ** 2, abs_tol=1e-9
        )
