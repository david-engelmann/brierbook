use std::collections::BTreeMap;

use brierbook::{score_bts, Market, ScoringRule};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let judges = vec![
        "clone_a".to_owned(),
        "clone_b".to_owned(),
        "calibrated".to_owned(),
    ];
    let mut market = Market::new(judges, 100.0, 50.0, 0.25, 1.2, 4.0, 1.0, ScoringRule::Brier)?;

    for m in 0..24 {
        let y = u8::from(m % 2 == 0);
        let p_cal = if y == 1 { 0.88 } else { 0.12 };
        let p_clone = if m % 3 == 0 { 0.92 } else { 0.10 };
        let preds = BTreeMap::from([
            ("clone_a".to_owned(), p_clone),
            ("clone_b".to_owned(), p_clone),
            ("calibrated".to_owned(), p_cal),
        ]);
        let mid = format!("m_{m}");
        market.quote(&mid, &preds)?;
        market.settle(&mid, y)?;
    }

    let probe = market.quote(
        "probe",
        &BTreeMap::from([
            ("clone_a".to_owned(), 0.90),
            ("clone_b".to_owned(), 0.90),
            ("calibrated".to_owned(), 0.15),
        ]),
    )?;
    println!(
        "Consensus p_market={:.4} effective_n={:.3} weights={:?}",
        probe.p_market, probe.effective_n, probe.weights
    );

    let bts = score_bts(
        &[0, 0, 0, 0, 1],
        &[
            vec![0.95, 0.05],
            vec![0.95, 0.05],
            vec![0.95, 0.05],
            vec![0.95, 0.05],
            vec![0.80, 0.20],
        ],
    )?;
    println!(
        "BTS winning_option={} option_scores={:?}",
        bts.winning_option, bts.option_scores
    );
    Ok(())
}
