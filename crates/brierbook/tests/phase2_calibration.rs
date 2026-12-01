//! Phase 2 oracles: per-judge calibration reports (reliability
//! bins + ECE) and the centered Welford categorical residual
//! correlation, checked against hand computations, a batch
//! two-pass recomputation, and the binary market at K = 2.

use std::collections::BTreeMap;

use brierbook::{BrierbookError, CategoricalMarket, Market, ScoringRule};

fn next_u64(state: &mut u64) -> u64 {
    let mut z = *state;
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    *state = z;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn next_f64(state: &mut u64) -> f64 {
    (next_u64(state) >> 11) as f64 / (1u64 << 53) as f64
}

fn binary_market(judges: &[&str]) -> Market {
    Market::new(
        judges.iter().map(|s| s.to_string()).collect(),
        100.0,
        50.0,
        0.25,
        1.0,
        5.0,
        1.0,
        ScoringRule::Brier,
    )
    .unwrap()
}

#[test]
fn binary_calibration_matches_hand_computation() {
    let mut m = binary_market(&["a", "b"]);
    let forecasts = [0.15, 0.15, 0.85, 0.85, 0.5];
    let outcomes = [0_u8, 1, 1, 1, 0];
    for (t, (&p, &y)) in forecasts.iter().zip(outcomes.iter()).enumerate() {
        let mid = format!("m{t}");
        let mut preds = BTreeMap::new();
        preds.insert("a".to_string(), p);
        preds.insert("b".to_string(), 0.5);
        m.quote(&mid, &preds).unwrap();
        m.settle(&mid, y).unwrap();
    }
    let rep = m.calibration_report("a").unwrap();
    assert_eq!(rep.observations, 5.0);
    assert_eq!(rep.bins.len(), 10);
    // Bin 1: two 0.15 forecasts, outcomes {0, 1}.
    let b1 = &rep.bins[1];
    assert_eq!(b1.count, 2.0);
    assert!((b1.mean_forecast.unwrap() - 0.15).abs() < 1e-12);
    assert!((b1.observed_frequency.unwrap() - 0.5).abs() < 1e-12);
    // Bin 8: two 0.85 forecasts, outcomes {1, 1}.
    let b8 = &rep.bins[8];
    assert_eq!(b8.count, 2.0);
    assert!((b8.observed_frequency.unwrap() - 1.0).abs() < 1e-12);
    // Bin 5: one 0.5 forecast, outcome 0.
    assert_eq!(rep.bins[5].count, 1.0);
    // ECE = (2/5)(0.35) + (2/5)(0.15) + (1/5)(0.5) = 0.30; MCE = 0.5.
    assert!((rep.ece - 0.30).abs() < 1e-12, "ece {}", rep.ece);
    assert!((rep.mce - 0.5).abs() < 1e-12, "mce {}", rep.mce);
    // Empty bins carry no means.
    assert!(rep.bins[0].mean_forecast.is_none());
    assert!(rep.bins[0].observed_frequency.is_none());
}

#[test]
fn categorical_calibration_pools_per_class() {
    let judges = vec!["a".to_string()];
    let mut cm = CategoricalMarket::new(
        judges,
        3,
        100.0,
        50.0,
        0.25,
        1.0,
        5.0,
        1.0,
        ScoringRule::Brier,
    )
    .unwrap();
    let mut preds = BTreeMap::new();
    preds.insert("a".to_string(), vec![0.7, 0.2, 0.1]);
    cm.quote("m0", &preds).unwrap();
    cm.settle("m0", 0).unwrap();
    let mut preds = BTreeMap::new();
    preds.insert("a".to_string(), vec![0.2, 0.6, 0.2]);
    cm.quote("m1", &preds).unwrap();
    cm.settle("m1", 2).unwrap();

    let rep = cm.calibration_report("a").unwrap();
    // Six (class probability, indicator) pairs.
    assert_eq!(rep.observations, 6.0);
    assert_eq!(rep.bins[7].count, 1.0);
    assert!((rep.bins[7].observed_frequency.unwrap() - 1.0).abs() < 1e-12);
    assert_eq!(rep.bins[2].count, 3.0);
    assert!((rep.bins[2].observed_frequency.unwrap() - 1.0 / 3.0).abs() < 1e-12);
    // ECE = (1/6)(0.3) + (3/6)(2/15) + (1/6)(0.1) + (1/6)(0.6).
    let expected = (0.3 + 3.0 * (2.0 / 15.0) + 0.1 + 0.6) / 6.0;
    assert!((rep.ece - expected).abs() < 1e-9, "ece {}", rep.ece);
    assert!((rep.mce - 0.6).abs() < 1e-12);
}

#[test]
fn calibration_report_unknown_judge_and_empty() {
    let m = binary_market(&["a", "b"]);
    assert!(matches!(
        m.calibration_report("ghost"),
        Err(BrierbookError::UnknownJudge(_))
    ));
    let rep = m.calibration_report("a").unwrap();
    assert_eq!(rep.observations, 0.0);
    assert_eq!(rep.ece, 0.0);
    assert_eq!(rep.mce, 0.0);
    assert!(rep.bins.iter().all(|b| b.count == 0.0));
}

#[test]
fn k2_categorical_correlation_equals_binary() {
    // The categorical residual vector at K = 2 is (-r, r) for the
    // binary residual r, so the centered moments are exactly twice
    // the binary ones and the shrunk correlation must agree.
    for &(ff, shrink) in &[(1.0_f64, 5.0_f64), (0.9, 2.0)] {
        let judges: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
        let mut bin = Market::with_options(
            judges.clone(),
            100.0,
            50.0,
            0.25,
            1.0,
            shrink,
            1.0,
            ScoringRule::Brier,
            ff,
            1.0,
            false,
            100_000,
        )
        .unwrap();
        let mut cat = CategoricalMarket::with_options(
            judges,
            2,
            100.0,
            50.0,
            0.25,
            1.0,
            shrink,
            1.0,
            ScoringRule::Brier,
            ff,
            1.0,
            false,
            100_000,
        )
        .unwrap();
        let mut state = 0x125E_ED64_u64;
        for t in 0..60 {
            let mid = format!("m{t}");
            let mut bin_preds = BTreeMap::new();
            let mut cat_preds = BTreeMap::new();
            for j in ["a", "b", "c"] {
                let p = 0.05 + 0.9 * next_f64(&mut state);
                bin_preds.insert(j.to_string(), p);
                cat_preds.insert(j.to_string(), vec![1.0 - p, p]);
            }
            let y = u8::from(next_f64(&mut state) < 0.5);
            bin.quote(&mid, &bin_preds).unwrap();
            bin.settle(&mid, y).unwrap();
            cat.quote(&mid, &cat_preds).unwrap();
            cat.settle(&mid, usize::from(y)).unwrap();
            for (x, z) in [("a", "b"), ("a", "c"), ("b", "c")] {
                let rb = bin.residual_correlation(x, z).unwrap();
                let rc = cat.residual_correlation(x, z).unwrap();
                assert!(
                    (rb - rc).abs() < 1e-12,
                    "ff={ff} t={t} pair {x},{z}: binary {rb} vs categorical {rc}"
                );
            }
        }
    }
}

#[test]
fn categorical_centered_moments_match_batch_recomputation() {
    // ff = 1: the streaming centered Welford moments must equal a
    // plain two-pass batch computation over the recorded residuals.
    let judges: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
    let mut cat = CategoricalMarket::with_options(
        judges,
        3,
        100.0,
        50.0,
        0.25,
        1.0,
        3.0,
        1.0,
        ScoringRule::Brier,
        1.0,
        1.0,
        false,
        100_000,
    )
    .unwrap();
    let mut state = 0x00BA_7CE5_u64;
    // Record (judge_idx, residual vector) per market for judges a, b.
    let mut rec_a: Vec<Vec<f64>> = Vec::new();
    let mut rec_b: Vec<Vec<f64>> = Vec::new();
    for t in 0..80 {
        let mid = format!("m{t}");
        let mut preds = BTreeMap::new();
        let mut vecs: Vec<Vec<f64>> = Vec::new();
        for j in ["a", "b", "c"] {
            let mut v: Vec<f64> = (0..3).map(|_| 0.05 + next_f64(&mut state)).collect();
            let s: f64 = v.iter().sum();
            for x in v.iter_mut() {
                *x /= s;
            }
            vecs.push(v.clone());
            preds.insert(j.to_string(), v);
        }
        let outcome = (next_u64(&mut state) % 3) as usize;
        cat.quote(&mid, &preds).unwrap();
        cat.settle(&mid, outcome).unwrap();
        let resid = |v: &[f64]| -> Vec<f64> {
            (0..3)
                .map(|c| v[c] - if c == outcome { 1.0 } else { 0.0 })
                .collect()
        };
        rec_a.push(resid(&vecs[0]));
        rec_b.push(resid(&vecs[1]));
    }
    let n = rec_a.len() as f64;
    let mean = |rec: &[Vec<f64>]| -> Vec<f64> {
        let mut mu = vec![0.0; 3];
        for r in rec {
            for c in 0..3 {
                mu[c] += r[c] / n;
            }
        }
        mu
    };
    let (ma, mb) = (mean(&rec_a), mean(&rec_b));
    let (mut m2a, mut m2b, mut cov) = (0.0, 0.0, 0.0);
    for t in 0..rec_a.len() {
        let (mut da, mut db, mut dc) = (0.0, 0.0, 0.0);
        for c in 0..3 {
            let xa = rec_a[t][c] - ma[c];
            let xb = rec_b[t][c] - mb[c];
            da += xa * xa;
            db += xb * xb;
            dc += xa * xb;
        }
        m2a += da;
        m2b += db;
        cov += dc;
    }
    let raw = cov / (m2a * m2b).sqrt();
    let expected = raw * (n / (n + 3.0));
    let got = cat.residual_correlation("a", "b").unwrap();
    assert!(
        (got - expected).abs() < 1e-9,
        "streaming {got} vs batch {expected}"
    );
}

#[test]
fn centering_removes_shared_bias() {
    // Both judges share a large common residual mean (outcomes are
    // always class 0, both put mean 0.5 on it) but their deviations
    // are perfectly anti-phase. The old uncentered accumulation
    // reports the cosine of the raw residuals (strongly positive);
    // the centered correlation must be strongly negative.
    let judges: Vec<String> = vec!["a".into(), "b".into()];
    let mut cat = CategoricalMarket::new(
        judges,
        3,
        100.0,
        50.0,
        0.25,
        1.0,
        1.0,
        1.0,
        ScoringRule::Brier,
    )
    .unwrap();
    let hi = vec![0.7, 0.2, 0.1];
    let lo = vec![0.3, 0.4, 0.3];
    let mut rec_a: Vec<Vec<f64>> = Vec::new();
    let mut rec_b: Vec<Vec<f64>> = Vec::new();
    for t in 0..40 {
        let mid = format!("m{t}");
        let (pa, pb) = if t % 2 == 0 { (&hi, &lo) } else { (&lo, &hi) };
        let mut preds = BTreeMap::new();
        preds.insert("a".to_string(), pa.clone());
        preds.insert("b".to_string(), pb.clone());
        cat.quote(&mid, &preds).unwrap();
        cat.settle(&mid, 0).unwrap();
        let resid = |v: &[f64]| -> Vec<f64> { vec![v[0] - 1.0, v[1], v[2]] };
        rec_a.push(resid(pa));
        rec_b.push(resid(pb));
    }
    // Independent recomputation of the old uncentered cosine.
    let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
    for t in 0..rec_a.len() {
        for c in 0..3 {
            dot += rec_a[t][c] * rec_b[t][c];
            na += rec_a[t][c] * rec_a[t][c];
            nb += rec_b[t][c] * rec_b[t][c];
        }
    }
    let cosine = dot / (na * nb).sqrt();
    assert!(cosine > 0.5, "test design: uncentered cosine {cosine}");
    let rho = cat.residual_correlation("a", "b").unwrap();
    assert!(rho < -0.9, "centered rho {rho} must be strongly negative");
}

#[test]
fn calibration_and_means_snapshot_roundtrip_and_legacy() {
    let judges: Vec<String> = vec!["a".into(), "b".into()];
    let mut cat = CategoricalMarket::new(
        judges,
        3,
        100.0,
        50.0,
        0.25,
        1.0,
        5.0,
        1.0,
        ScoringRule::Brier,
    )
    .unwrap();
    let mut state = 0x001E_6AC1_u64;
    let run = |cm: &mut CategoricalMarket, state: &mut u64, start: usize, n: usize| {
        for t in start..start + n {
            let mid = format!("m{t}");
            let mut preds = BTreeMap::new();
            for j in ["a", "b"] {
                let mut v: Vec<f64> = (0..3).map(|_| 0.05 + next_f64(state)).collect();
                let s: f64 = v.iter().sum();
                for x in v.iter_mut() {
                    *x /= s;
                }
                preds.insert(j.to_string(), v);
            }
            let outcome = (next_u64(state) % 3) as usize;
            cm.quote(&mid, &preds).unwrap();
            cm.settle(&mid, outcome).unwrap();
        }
    };
    run(&mut cat, &mut state, 0, 12);
    // Leave one market open in the snapshot: restored open markets
    // are settled by the fuzz below (a mutated judge index in an
    // open entry once parsed cleanly and panicked at settle).
    let mut open_preds = BTreeMap::new();
    open_preds.insert("a".to_string(), vec![0.5, 0.3, 0.2]);
    open_preds.insert("b".to_string(), vec![0.2, 0.3, 0.5]);
    cat.quote("open1", &open_preds).unwrap();
    let bytes = cat.to_bytes();
    let rep_at_snapshot = cat.calibration_report("a").unwrap();
    let mut restored = CategoricalMarket::from_bytes(&bytes).unwrap();
    assert_eq!(
        restored.calibration_report("a").unwrap(),
        cat.calibration_report("a").unwrap()
    );
    assert_eq!(
        restored.residual_correlation("a", "b").unwrap(),
        cat.residual_correlation("a", "b").unwrap()
    );
    // Continue both on the same stream: reports stay identical.
    let mut s1 = 0x00C0_FFEE_u64;
    let mut s2 = 0x00C0_FFEE_u64;
    run(&mut cat, &mut s1, 100, 6);
    run(&mut restored, &mut s2, 100, 6);
    assert_eq!(
        restored.calibration_report("b").unwrap(),
        cat.calibration_report("b").unwrap()
    );
    assert!(
        (restored.residual_correlation("a", "b").unwrap()
            - cat.residual_correlation("a", "b").unwrap())
        .abs()
            < 1e-12
    );

    // Legacy categorical snapshot: drop the trailing means section
    // (m^2 slots * 2 vectors * K outcomes * 8 bytes).
    let legacy_len = bytes.len() - (2 * 2) * 2 * 3 * 8;
    let legacy = CategoricalMarket::from_bytes(&bytes[..legacy_len]).unwrap();
    assert_eq!(legacy.calibration_report("a").unwrap(), rep_at_snapshot);

    // Legacy binary snapshot: drop the calibration section
    // (m judges * 10 bins * 3 f64 * 8 bytes).
    let mut bin = binary_market(&["a", "b"]);
    let mut preds = BTreeMap::new();
    preds.insert("a".to_string(), 0.7);
    preds.insert("b".to_string(), 0.3);
    bin.quote("x", &preds).unwrap();
    bin.settle("x", 1).unwrap();
    let bbytes = bin.to_bytes();
    let blegacy_len = bbytes.len() - 2 * 10 * 3 * 8;
    let blegacy = Market::from_bytes(&bbytes[..blegacy_len]).unwrap();
    assert_eq!(blegacy.calibration_report("a").unwrap().observations, 0.0);
    let brestored = Market::from_bytes(&bbytes).unwrap();
    assert_eq!(brestored.calibration_report("a").unwrap().observations, 1.0);

    // Mutation fuzz with use: restored objects must never panic.
    let mut rng = 0xF022_u64;
    for _ in 0..10_000 {
        let mut mb = bytes.clone();
        let idx = (next_f64(&mut rng) * mb.len() as f64) as usize;
        mb[idx] ^= (next_f64(&mut rng) * 256.0) as u8;
        if let Ok(mut m2) = CategoricalMarket::from_bytes(&mb) {
            let _ = m2.residual_correlation("a", "b");
            let _ = m2.calibration_report("a");
            // Settle the restored open market if it survived.
            let _ = m2.settle("open1", 1);
            let mut p2 = BTreeMap::new();
            p2.insert("a".to_string(), vec![0.5, 0.3, 0.2]);
            p2.insert("b".to_string(), vec![0.2, 0.3, 0.5]);
            if m2.quote("fuzz_market", &p2).is_ok() {
                let _ = m2.settle("fuzz_market", 1);
            }
        }
    }
}

#[test]
fn serde_restore_enforces_pair_mean_lengths() {
    // A hand-crafted serde restore can carry pair-mean vectors
    // that are not exactly n_outcomes long; the first settle must
    // rebuild them rather than panic by index.
    let judges: Vec<String> = vec!["a".into(), "b".into()];
    let mut cat = CategoricalMarket::new(
        judges,
        3,
        100.0,
        50.0,
        0.25,
        1.0,
        5.0,
        1.0,
        ScoringRule::Brier,
    )
    .unwrap();
    let mut preds = BTreeMap::new();
    preds.insert("a".to_string(), vec![0.6, 0.3, 0.1]);
    preds.insert("b".to_string(), vec![0.2, 0.3, 0.5]);
    cat.quote("m0", &preds).unwrap();
    cat.settle("m0", 0).unwrap();

    let json = serde_json::to_string(&cat).unwrap();
    let restored: CategoricalMarket = serde_json::from_str(&json).unwrap();
    assert_eq!(
        restored.calibration_report("a").unwrap().observations,
        cat.calibration_report("a").unwrap().observations
    );
    assert!(
        (restored.residual_correlation("a", "b").unwrap()
            - cat.residual_correlation("a", "b").unwrap())
        .abs()
            < 1e-12
    );

    let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
    for entry in v["pair_residual_means"].as_array_mut().unwrap() {
        entry[0] = serde_json::json!([0.1]);
        entry[1] = serde_json::json!([]);
    }
    let mut tampered: CategoricalMarket = serde_json::from_value(v).unwrap();
    let mut preds = BTreeMap::new();
    preds.insert("a".to_string(), vec![0.5, 0.3, 0.2]);
    preds.insert("b".to_string(), vec![0.2, 0.3, 0.5]);
    tampered.quote("m1", &preds).unwrap();
    tampered.settle("m1", 2).unwrap();
    let rho = tampered.residual_correlation("a", "b").unwrap();
    assert!(rho.is_finite() && (-1.0..=1.0).contains(&rho));
    // And the healed market snapshots and restores cleanly.
    let rt = CategoricalMarket::from_bytes(&tampered.to_bytes()).unwrap();
    assert_eq!(
        rt.calibration_report("a").unwrap().observations,
        tampered.calibration_report("a").unwrap().observations
    );
}
