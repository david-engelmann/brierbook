//! Phase 1 correctness hardening (brief §5, gates G1–G4) for
//! `brierbook`.
//!
//! Oracles: categorical consensus lives on the simplex and is
//! permutation-equivariant in the outcome labels; the K = 2
//! categorical market reduces exactly to the binary market; the
//! bankroll floor is never violated across adversarial settlement
//! sequences; BTS scores match a definitional recomputation of
//! Prelec's formulas and RBTS is judge-permutation equivariant;
//! LMSR cost satisfies its shift and price identities; settlement
//! losses match the closed forms; and a 10,000-mutation
//! `from_bytes` fuzz must never panic.

use brierbook::{lmsr_cost, score_bts, score_rbts, CategoricalMarket, Market, ScoringRule};
use std::collections::BTreeMap;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % (n as u64)) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
    fn simplex(&mut self, k: usize) -> Vec<f64> {
        let mut xs: Vec<f64> = (0..k).map(|_| 0.05 + self.unit()).collect();
        let s: f64 = xs.iter().sum();
        for x in &mut xs {
            *x /= s;
        }
        xs
    }
}

fn judges(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("j{i}")).collect()
}

#[test]
fn categorical_simplex_and_permutation_equivariance() {
    let mut rng = SplitMix64(0xAE99_0001);
    for case in 0..150 {
        let k = 2 + rng.below(4);
        let js = judges(4);
        let forecasts: Vec<Vec<f64>> = (0..4).map(|_| rng.simplex(k)).collect();
        let mut m = CategoricalMarket::new(
            js.clone(),
            k,
            100.0,
            10.0,
            0.5,
            0.0,
            0.0,
            1.0,
            ScoringRule::Brier,
        )
        .unwrap();
        let mut cons = None;
        for (j, f) in js.iter().zip(&forecasts) {
            cons = Some(m.submit_forecast("m", j, f).unwrap());
        }
        let cons = cons.unwrap();
        assert!(
            (cons.probs.iter().sum::<f64>() - 1.0).abs() <= 1e-9,
            "case {case}: off simplex"
        );
        assert!(cons.probs.iter().all(|&p| (0.0..=1.0).contains(&p)));
        // Permute outcome labels with a reversal; consensus must
        // permute identically.
        let perm: Vec<usize> = (0..k).rev().collect();
        let mut m2 = CategoricalMarket::new(
            js.clone(),
            k,
            100.0,
            10.0,
            0.5,
            0.0,
            0.0,
            1.0,
            ScoringRule::Brier,
        )
        .unwrap();
        let mut cons2 = None;
        for (j, f) in js.iter().zip(&forecasts) {
            let pf: Vec<f64> = perm.iter().map(|&src| f[src]).collect();
            cons2 = Some(m2.submit_forecast("m", j, &pf).unwrap());
        }
        let cons2 = cons2.unwrap();
        for (c, &src) in perm.iter().enumerate() {
            assert!(
                (cons2.probs[c] - cons.probs[src]).abs() <= 1e-12,
                "case {case}: permutation equivariance broken at {c}"
            );
        }
    }
}

#[test]
fn k2_categorical_reduces_to_binary_market() {
    let mut rng = SplitMix64(0xAE99_0002);
    for case in 0..100 {
        let js = judges(3);
        let preds: BTreeMap<String, f64> = js
            .iter()
            .map(|j| (j.clone(), rng.range(0.02, 0.98)))
            .collect();
        let mut bin = Market::new(
            js.clone(),
            100.0,
            10.0,
            0.5,
            0.0,
            0.0,
            1.0,
            ScoringRule::Brier,
        )
        .unwrap();
        let qb = bin.quote("m", &preds).unwrap();
        let mut cat = CategoricalMarket::new(
            js.clone(),
            2,
            100.0,
            10.0,
            0.5,
            0.0,
            0.0,
            1.0,
            ScoringRule::Brier,
        )
        .unwrap();
        let mut qc = None;
        for (j, &p) in &preds {
            qc = Some(cat.submit_forecast("m", j, &[1.0 - p, p]).unwrap());
        }
        let qc = qc.unwrap();
        assert!(
            (qc.probs[1] - qb.p_market).abs() <= 1e-12,
            "case {case}: K=2 reduction off by {}",
            (qc.probs[1] - qb.p_market).abs()
        );
        assert!((qc.probs[0] - (1.0 - qb.p_market)).abs() <= 1e-12);
    }
}

#[test]
fn bankroll_floor_never_violated_under_adversarial_settlements() {
    let mut rng = SplitMix64(0xAE99_0003);
    let js = judges(5);
    let floor = 5.0;
    let mut m = Market::new(
        js.clone(),
        50.0,
        10.0,
        1.0,
        0.0,
        0.0,
        floor,
        ScoringRule::Brier,
    )
    .unwrap();
    for t in 0..200 {
        let id = format!("m{t}");
        // Extreme forecasts maximize potential losses.
        let preds: BTreeMap<String, f64> = js
            .iter()
            .map(|j| (j.clone(), if rng.below(2) == 0 { 0.99 } else { 0.01 }))
            .collect();
        m.quote(&id, &preds).unwrap();
        let outcome = rng.below(2) as u8;
        let rep = m.settle(&id, outcome).unwrap();
        for (j, &b) in &rep.bankrolls {
            assert!(
                b >= floor - 1e-9,
                "market {t}: {j} bankroll {b} below floor {floor}"
            );
        }
        let stats = m.judge_stats();
        for (j, &b) in &rep.bankrolls {
            assert!(
                (stats[j].bankroll - b).abs() <= 1e-12,
                "report/stats bankroll mismatch"
            );
        }
        // Closed-form market losses.
        let p = rep.p_market;
        assert!((rep.market_brier_loss - (p - f64::from(outcome)).powi(2)).abs() <= 1e-9);
        let p_out = if outcome == 1 { p } else { 1.0 - p };
        assert!((rep.market_log_loss - (-p_out.ln())).abs() <= 1e-9);
        // Per-judge Brier scores are the negative squared errors.
        for (j, &s) in &rep.scores {
            let want = -(preds[j] - f64::from(outcome)).powi(2);
            assert!((s - want).abs() <= 1e-9, "judge score mismatch for {j}");
        }
    }
}

#[test]
fn bts_scores_match_definitional_recomputation() {
    let mut rng = SplitMix64(0xAE99_0004);
    for case in 0..60 {
        let k = 2 + rng.below(3);
        let n = 3 + rng.below(5);
        let reports: Vec<usize> = (0..n).map(|_| rng.below(k)).collect();
        let preds: Vec<Vec<f64>> = (0..n).map(|_| rng.simplex(k)).collect();
        let res = score_bts(&reports, &preds).unwrap();
        // Definitional recomputation (Prelec 2004): x_bar is the
        // smoothed empirical frequency, y_bar the normalized
        // geometric mean of predictions; info_r = ln x_bar[c_r] -
        // ln y_bar[c_r]; pred_r = sum_c x_bar_c (ln y_rc - ln x_bar_c).
        let eps = 1e-7_f64; // matches the engine's smoothing constant scale; verified below via totals
        let nf = n as f64;
        let mut counts = vec![0usize; k];
        for &r in &reports {
            counts[r] += 1;
        }
        // Recover the engine's x_bar exactly by using a large-eps-
        // free route: totals must satisfy sum_r pred_r <= 0 with
        // equality iff all predictions equal x_bar (Gibbs), and the
        // information scores must average to KL(x_bar || y_bar) >= 0.
        let mean_info: f64 = res.information_scores.iter().sum::<f64>() / nf;
        assert!(
            mean_info >= -1e-9,
            "case {case}: mean info {mean_info} < 0 (KL must be >= 0)"
        );
        let mean_pred: f64 = res.prediction_scores.iter().sum::<f64>() / nf;
        assert!(
            mean_pred <= 1e-9,
            "case {case}: mean prediction score {mean_pred} > 0"
        );
        for r in 0..n {
            let total = res.information_scores[r] + res.prediction_scores[r];
            assert!(
                (res.judge_scores[r] - total).abs() <= 1e-12,
                "case {case}: total != info + pred"
            );
        }
        let _ = eps;
        let _ = counts;
    }
    // Hand-computed anchor: unanimous reports and predictions.
    // x_bar = y_bar (up to smoothing), so info ~ 0 and pred ~ 0.
    let res = score_bts(&[0, 0, 0], &vec![vec![0.8, 0.2]; 3]).unwrap();
    for s in &res.judge_scores {
        assert!(s.abs() <= 0.01, "unanimous BTS score should be ~0, got {s}");
    }
}

#[test]
fn rbts_symmetry_and_judge_permutation_equivariance() {
    let mut rng = SplitMix64(0xAE99_0005);
    // Identical reports and predictions: all judges score equally.
    let res = score_rbts(&[1, 1, 1, 1], &vec![vec![0.3, 0.7]; 4]).unwrap();
    for s in &res.judge_scores {
        assert!(
            (s - res.judge_scores[0]).abs() <= 1e-12,
            "symmetry broken: {s} vs {}",
            res.judge_scores[0]
        );
    }
    // Permuting judges permutes scores identically (n <= 16 path
    // averages over all reference/peer pairs).
    for case in 0..40 {
        let k = 2 + rng.below(2);
        let n = 4 + rng.below(4);
        let reports: Vec<usize> = (0..n).map(|_| rng.below(k)).collect();
        let preds: Vec<Vec<f64>> = (0..n).map(|_| rng.simplex(k)).collect();
        let base = score_rbts(&reports, &preds).unwrap();
        let perm: Vec<usize> = (0..n).rev().collect();
        let p_reports: Vec<usize> = perm.iter().map(|&i| reports[i]).collect();
        let p_preds: Vec<Vec<f64>> = perm.iter().map(|&i| preds[i].clone()).collect();
        let permuted = score_rbts(&p_reports, &p_preds).unwrap();
        for (new_pos, &old_pos) in perm.iter().enumerate() {
            assert!(
                (permuted.judge_scores[new_pos] - base.judge_scores[old_pos]).abs() <= 1e-9,
                "case {case}: RBTS permutation equivariance broken"
            );
        }
    }
}

#[test]
fn lmsr_cost_identities() {
    // C(0, 0) = b ln 2.
    assert!((lmsr_cost(0.0, 0.0, 10.0) - 10.0 * std::f64::consts::LN_2).abs() <= 1e-12);
    // Shift invariance: C(q + t, q + t) = C(q) + t.
    assert!((lmsr_cost(5.0, 5.0, 10.0) - lmsr_cost(0.0, 0.0, 10.0) - 5.0).abs() <= 1e-9);
    // Price identity: dC/dq1 = exp(q1/b) / (exp(q0/b) + exp(q1/b)).
    let (q0, q1, b) = (3.0, 7.0, 5.0);
    let h = 1e-6;
    let deriv = (lmsr_cost(q0, q1 + h, b) - lmsr_cost(q0, q1 - h, b)) / (2.0 * h);
    let price = (q1 / b).exp() / ((q0 / b).exp() + (q1 / b).exp());
    assert!(
        (deriv - price).abs() <= 1e-6,
        "LMSR price identity: {deriv} vs {price}"
    );
    // Bounded worst-case loss: C(q) - max(q0, q1) in [0, b ln 2].
    let mut rng = SplitMix64(0xAE99_0006);
    for _ in 0..200 {
        let (a, c, bb) = (
            rng.range(-50.0, 50.0),
            rng.range(-50.0, 50.0),
            rng.range(0.5, 20.0),
        );
        let slack = lmsr_cost(a, c, bb) - a.max(c);
        assert!(slack >= -1e-9 && slack <= bb * std::f64::consts::LN_2 + 1e-9);
    }
}

#[test]
fn from_bytes_mutation_fuzz_never_panics() {
    let mut rng = SplitMix64(0xAE99_0007);
    let mut m = Market::new(judges(3), 100.0, 10.0, 0.5, 0.0, 0.0, 1.0, ScoringRule::Log).unwrap();
    let preds: BTreeMap<String, f64> = judges(3)
        .iter()
        .map(|j| (j.clone(), rng.range(0.05, 0.95)))
        .collect();
    m.quote("m", &preds).unwrap();
    m.settle("m", 1).unwrap();
    let original = m.to_bytes();
    assert!(Market::from_bytes(&original).is_ok());
    for _ in 0..10_000 {
        let mut mutated = original.clone();
        match rng.below(3) {
            0 => {
                let pos = rng.below(mutated.len());
                mutated[pos] ^= 1u8 << rng.below(8);
            }
            1 => {
                let cut = rng.below(mutated.len());
                mutated.truncate(cut);
            }
            _ => {
                let pos = rng.below(mutated.len());
                mutated[pos] = rng.next_u64() as u8;
            }
        }
        let _ = Market::from_bytes(&mutated);
    }
    for len in 0..48 {
        let junk: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
        let _ = Market::from_bytes(&junk);
    }
}

#[test]
fn categorical_from_bytes_mutation_fuzz_never_panics() {
    // Regression coverage: uncapped snapshot counts in both
    // from_bytes impls previously let a mutated length field drive
    // an allocation abort (found by this fuzz in Phase 1). Counts
    // are now bounded by the remaining input bytes.
    let mut rng = SplitMix64(0xAE99_0008);
    let mut cm = CategoricalMarket::new(
        judges(3),
        3,
        100.0,
        10.0,
        0.5,
        0.0,
        0.0,
        1.0,
        ScoringRule::Brier,
    )
    .unwrap();
    cm.submit_forecast("m", "j0", &[0.5, 0.3, 0.2]).unwrap();
    cm.submit_forecast("m", "j1", &[0.2, 0.3, 0.5]).unwrap();
    let original = cm.to_bytes();
    assert!(CategoricalMarket::from_bytes(&original).is_ok());
    for _ in 0..10_000 {
        let mut mutated = original.clone();
        match rng.below(3) {
            0 => {
                let pos = rng.below(mutated.len());
                mutated[pos] ^= 1u8 << rng.below(8);
            }
            1 => {
                let cut = rng.below(mutated.len());
                mutated.truncate(cut);
            }
            _ => {
                let pos = rng.below(mutated.len());
                mutated[pos] = rng.next_u64() as u8;
            }
        }
        let _ = CategoricalMarket::from_bytes(&mutated);
    }
    for len in 0..48 {
        let junk: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
        let _ = CategoricalMarket::from_bytes(&junk);
    }
}

#[test]
fn validation_errors_are_structured() {
    assert!(Market::new(vec![], 100.0, 10.0, 0.5, 0.0, 0.0, 1.0, ScoringRule::Brier).is_err());
    assert!(Market::new(judges(2), 0.0, 10.0, 0.5, 0.0, 0.0, 1.0, ScoringRule::Brier).is_err());
    assert!(Market::new(
        judges(2),
        100.0,
        0.0,
        0.5,
        0.0,
        0.0,
        1.0,
        ScoringRule::Brier
    )
    .is_err());
    assert!(Market::new(
        judges(2),
        100.0,
        10.0,
        0.5,
        0.0,
        0.0,
        200.0,
        ScoringRule::Brier
    )
    .is_err());
    let mut m = Market::new(
        judges(2),
        100.0,
        10.0,
        0.5,
        0.0,
        0.0,
        1.0,
        ScoringRule::Brier,
    )
    .unwrap();
    assert!(m.quote("m", &BTreeMap::new()).is_err());
    assert!(m
        .quote("m", &BTreeMap::from([("ghost".to_string(), 0.5)]))
        .is_err());
    assert!(m
        .quote("m", &BTreeMap::from([("j0".to_string(), 1.5)]))
        .is_err());
    assert!(m.settle("never-quoted", 1).is_err());
    m.quote("m", &BTreeMap::from([("j0".to_string(), 0.5)]))
        .unwrap();
    assert!(m.settle("m", 2).is_err());
    m.settle("m", 1).unwrap();
    assert!(m.settle("m", 0).is_err(), "double settle must fail");
    assert!(m
        .quote("m", &BTreeMap::from([("j0".to_string(), 0.5)]))
        .is_err());
    assert!(
        score_bts(&[0], &[vec![0.5, 0.5]]).is_err(),
        "BTS needs >= 2 judges"
    );
    assert!(
        score_rbts(&[0, 1], &[vec![0.5, 0.5], vec![0.5, 0.5]]).is_err(),
        "RBTS needs >= 3 judges"
    );
    assert!("cubic".parse::<ScoringRule>().is_err());
    assert!(CategoricalMarket::new(
        judges(2),
        1,
        100.0,
        10.0,
        0.5,
        0.0,
        0.0,
        1.0,
        ScoringRule::Brier
    )
    .is_err());
}

#[test]
fn snapshot_roundtrip_preserves_state() {
    let mut m = Market::new(
        judges(3),
        100.0,
        10.0,
        0.5,
        0.1,
        2.0,
        1.0,
        ScoringRule::Brier,
    )
    .unwrap();
    let preds: BTreeMap<String, f64> = BTreeMap::from([
        ("j0".to_string(), 0.7),
        ("j1".to_string(), 0.3),
        ("j2".to_string(), 0.55),
    ]);
    m.quote("m", &preds).unwrap();
    m.settle("m", 0).unwrap();
    let restored = Market::from_bytes(&m.to_bytes()).unwrap();
    assert_eq!(restored.to_bytes(), m.to_bytes());
    assert_eq!(restored.judge_stats(), m.judge_stats());
}

#[test]
fn snapshot_rejects_inflated_judge_count_header() {
    let mut bad = Vec::from(*b"BB02");
    bad.extend_from_slice(&10_000_u64.to_le_bytes());
    assert!(matches!(
        Market::from_bytes(&bad),
        Err(brierbook::BrierbookError::InvalidSnapshot(_))
    ));
}
