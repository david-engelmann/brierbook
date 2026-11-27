#![forbid(unsafe_code)]
//! Correlation-discounted LMSR forecasting market and Prelec Bayesian Truth Serum aggregator.
//!
//! `brierbook` aggregates multi-judge probabilistic forecasts via wealth-weighted,
//! residual-correlation-discounted log-odds LMSR equilibrium, settles bankrolls with strictly
//! proper scoring rules (`brier`, `log`), and implements Prelec (2004) Bayesian Truth Serum
//! (`score_bts`) for unverifiable multi-choice questions.
//!
//! # Quickstart
//!
//! ```rust
//! use std::collections::BTreeMap;
//! use brierbook::{score_bts, Market, ScoringRule};
//!
//! let judges = vec!["llm_a".into(), "llm_b".into(), "fast_cal".into()];
//! let mut market = Market::new(judges, 100.0, 50.0, 0.25, 1.0, 10.0, 1.0, ScoringRule::Brier).unwrap();
//!
//! let preds = BTreeMap::from([
//!     ("llm_a".into(), 0.85),
//!     ("llm_b".into(), 0.84),
//!     ("fast_cal".into(), 0.20),
//! ]);
//! let quote = market.quote("m1", &preds).unwrap();
//! assert!(quote.p_market > 0.0 && quote.p_market < 1.0);
//! let report = market.settle("m1", 0).unwrap();
//! assert_eq!(report.outcome, 0);
//!
//! let bts = score_bts(&[0, 0, 1], &[vec![0.9, 0.1], vec![0.9, 0.1], vec![0.67, 0.33]]).unwrap();
//! assert_eq!(bts.winning_option, 1);
//! ```

use std::collections::{BTreeMap, HashMap, HashSet};
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

const PROB_EPS: f64 = 1e-6;
const SIMPLEX_TOL: f64 = 1e-4;

/// Errors returned by `brierbook` constructors, market operations, and BTS scoring.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum BrierbookError {
    #[error("judges list must be non-empty")]
    EmptyJudges,
    #[error("judge id must be non-empty")]
    EmptyJudgeId,
    #[error("duplicate judge id: '{0}'")]
    DuplicateJudge(String),
    #[error("unknown judge id: '{0}'")]
    UnknownJudge(String),
    #[error("invalid initial_bankroll: {0} (must be finite and > 0)")]
    InvalidInitialBankroll(f64),
    #[error("invalid liquidity_b: {0} (must be finite and > 0)")]
    InvalidLiquidity(f64),
    #[error("invalid kelly_fraction: {0} (must be finite and >= 0)")]
    InvalidKellyFraction(f64),
    #[error("invalid corr_penalty: {0} (must be finite and >= 0)")]
    InvalidCorrPenalty(f64),
    #[error("invalid shrinkage_k: {0} (must be finite and >= 0)")]
    InvalidShrinkage(f64),
    #[error("invalid bankroll_floor: {floor} for initial_bankroll {initial} (must satisfy 0 < floor <= initial)")]
    InvalidBankrollFloor { floor: f64, initial: f64 },
    #[error("invalid scoring_rule: '{0}' (expected 'brier' or 'log')")]
    InvalidScoringRule(String),
    #[error("market_id must be non-empty")]
    EmptyMarketId,
    #[error("predictions map for market '{0}' must be non-empty")]
    EmptyPredictions(String),
    #[error("invalid prediction probability for judge '{judge}': {value} (must be finite and in [0, 1])")]
    InvalidProbability { judge: String, value: f64 },
    #[error("market '{0}' is already settled")]
    MarketAlreadySettled(String),
    #[error("unknown open market '{0}'")]
    UnknownMarket(String),
    #[error("invalid outcome: {0} (must be 0 or 1)")]
    InvalidOutcome(u8),
    #[error("BTS requires at least 2 judges and matching reports/peer_predictions lengths (got reports={reports}, preds={preds})")]
    InvalidBtsShape { reports: usize, preds: usize },
    #[error("BTS requires at least 2 options (got {0})")]
    InvalidBtsOptionCount(usize),
    #[error("BTS report at judge {judge} out of range: {report} >= {k}")]
    InvalidBtsReport {
        judge: usize,
        report: usize,
        k: usize,
    },
    #[error("BTS peer prediction at judge {judge} is invalid (length must be {k}, finite >= 0, summing to 1)")]
    InvalidBtsPrediction { judge: usize, k: usize },
}

/// Strictly proper scoring rule for market settlement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoringRule {
    Brier,
    Log,
}

impl ScoringRule {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Brier => "brier",
            Self::Log => "log",
        }
    }
}

impl FromStr for ScoringRule {
    type Err = BrierbookError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "brier" => Ok(Self::Brier),
            "log" => Ok(Self::Log),
            other => Err(BrierbookError::InvalidScoringRule(other.to_owned())),
        }
    }
}

fn log_sum_exp(values: &[f64]) -> f64 {
    let mut max_val = f64::NEG_INFINITY;
    for &v in values {
        if v > max_val {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        return max_val;
    }
    let sum_exp: f64 = values.iter().map(|&v| (v - max_val).exp()).sum();
    max_val + sum_exp.ln()
}

fn sigmoid(theta: f64) -> f64 {
    if theta >= 0.0 {
        1.0 / (1.0 + (-theta).exp())
    } else {
        let e = theta.exp();
        e / (1.0 + e)
    }
}

fn logit(p: f64) -> f64 {
    (p / (1.0 - p)).ln()
}

fn binary_entropy(p: f64) -> f64 {
    let pc = p.clamp(1e-15, 1.0 - 1e-15);
    -pc * pc.ln() - (1.0 - pc) * (1.0 - pc).ln()
}

/// LMSR cost function `C(q_0, q_1) = b * ln(exp(q_1 / b) + exp(q_0 / b))` stabilized via log-sum-exp.
#[must_use]
pub fn lmsr_cost(q0: f64, q1: f64, liquidity_b: f64) -> f64 {
    liquidity_b * log_sum_exp(&[q0 / liquidity_b, q1 / liquidity_b])
}

/// Aggregated market quote returned by [`Market::quote`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Consensus {
    pub market_id: String,
    pub p_market: f64,
    pub effective_n: f64,
    pub weights: BTreeMap<String, f64>,
    pub entropy: f64,
    pub lmsr_cost: f64,
}

/// Realized settlement summary returned by [`Market::settle`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SettlementReport {
    pub market_id: String,
    pub outcome: u8,
    pub p_market: f64,
    pub scores: BTreeMap<String, f64>,
    pub bankrolls: BTreeMap<String, f64>,
    pub market_brier_loss: f64,
    pub market_log_loss: f64,
}

/// Per-judge standing and historical performance statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JudgeStats {
    pub judge_id: String,
    pub bankroll: f64,
    pub markets_settled: usize,
    pub cumulative_score: f64,
    pub mean_brier_loss: f64,
    pub effective_weight: f64,
}

/// Output of Prelec (2004) Bayesian Truth Serum [`score_bts`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BtsResult {
    pub judge_scores: Vec<f64>,
    pub information_scores: Vec<f64>,
    pub prediction_scores: Vec<f64>,
    pub option_scores: Vec<f64>,
    pub winning_option: usize,
}

#[derive(Debug, Clone, Default)]
struct PairMoments {
    n: usize,
    mean_i: f64,
    mean_j: f64,
    m2_i: f64,
    m2_j: f64,
    cov_ij: f64,
}

impl PairMoments {
    fn update(&mut self, ri: f64, rj: f64) {
        self.n += 1;
        let nf = self.n as f64;
        let dx = ri - self.mean_i;
        let dy = rj - self.mean_j;
        self.mean_i += dx / nf;
        self.mean_j += dy / nf;
        let dx2 = ri - self.mean_i;
        let dy2 = rj - self.mean_j;
        self.m2_i += dx * dx2;
        self.m2_j += dy * dy2;
        self.cov_ij += dx * dy2;
    }

    fn shrunk_corr(&self, shrinkage_k: f64) -> f64 {
        if self.n < 2 || self.m2_i <= 1e-24 || self.m2_j <= 1e-24 {
            return 0.0;
        }
        let raw_corr = (self.cov_ij / (self.m2_i * self.m2_j).sqrt()).clamp(-1.0, 1.0);
        let nf = self.n as f64;
        let shrink = if nf + shrinkage_k > 0.0 {
            nf / (nf + shrinkage_k)
        } else {
            1.0
        };
        shrink * raw_corr
    }
}

#[derive(Debug, Clone)]
struct OpenMarket {
    p_market: f64,
    active_entries: Vec<(usize, f64, f64, f64)>, // (judge_idx, raw_p, clipped_p, raw_weight)
    #[allow(dead_code)]
    q0: f64,
    #[allow(dead_code)]
    q1: f64,
    #[allow(dead_code)]
    stakes: Vec<(usize, f64)>,
}

/// Correlation-discounted LMSR forecasting market.
#[derive(Debug, Clone)]
pub struct Market {
    judge_ids: Vec<String>,
    judge_index: HashMap<String, usize>,
    bankrolls: Vec<f64>,
    settled_counts: Vec<usize>,
    cum_scores: Vec<f64>,
    cum_brier_losses: Vec<f64>,
    pair_moments: Vec<PairMoments>, // dense n_judges x n_judges
    liquidity_b: f64,
    kelly_fraction: f64,
    corr_penalty: f64,
    shrinkage_k: f64,
    bankroll_floor: f64,
    scoring_rule: ScoringRule,
    open_markets: HashMap<String, OpenMarket>,
    settled_markets: HashSet<String>,
}

impl Market {
    /// Construct a new [`Market`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        judges: Vec<String>,
        initial_bankroll: f64,
        liquidity_b: f64,
        kelly_fraction: f64,
        corr_penalty: f64,
        shrinkage_k: f64,
        bankroll_floor: f64,
        scoring_rule: ScoringRule,
    ) -> Result<Self, BrierbookError> {
        if judges.is_empty() {
            return Err(BrierbookError::EmptyJudges);
        }
        if !initial_bankroll.is_finite() || initial_bankroll <= 0.0 {
            return Err(BrierbookError::InvalidInitialBankroll(initial_bankroll));
        }
        if !liquidity_b.is_finite() || liquidity_b <= 0.0 {
            return Err(BrierbookError::InvalidLiquidity(liquidity_b));
        }
        if !kelly_fraction.is_finite() || kelly_fraction < 0.0 {
            return Err(BrierbookError::InvalidKellyFraction(kelly_fraction));
        }
        if !corr_penalty.is_finite() || corr_penalty < 0.0 {
            return Err(BrierbookError::InvalidCorrPenalty(corr_penalty));
        }
        if !shrinkage_k.is_finite() || shrinkage_k < 0.0 {
            return Err(BrierbookError::InvalidShrinkage(shrinkage_k));
        }
        if !bankroll_floor.is_finite() || bankroll_floor <= 0.0 || bankroll_floor > initial_bankroll
        {
            return Err(BrierbookError::InvalidBankrollFloor {
                floor: bankroll_floor,
                initial: initial_bankroll,
            });
        }

        let mut judge_index = HashMap::with_capacity(judges.len());
        for (idx, id) in judges.iter().enumerate() {
            if id.trim().is_empty() {
                return Err(BrierbookError::EmptyJudgeId);
            }
            if judge_index.insert(id.clone(), idx).is_some() {
                return Err(BrierbookError::DuplicateJudge(id.clone()));
            }
        }

        let m = judges.len();
        Ok(Self {
            judge_ids: judges,
            judge_index,
            bankrolls: vec![initial_bankroll; m],
            settled_counts: vec![0; m],
            cum_scores: vec![0.0; m],
            cum_brier_losses: vec![0.0; m],
            pair_moments: vec![PairMoments::default(); m * m],
            liquidity_b,
            kelly_fraction,
            corr_penalty,
            shrinkage_k,
            bankroll_floor,
            scoring_rule,
            open_markets: HashMap::new(),
            settled_markets: HashSet::new(),
        })
    }

    fn rho_hat(&self, i: usize, j: usize) -> f64 {
        if i == j {
            1.0
        } else {
            let m = self.judge_ids.len();
            let (lo, hi) = if i < j { (i, j) } else { (j, i) };
            self.pair_moments[lo * m + hi].shrunk_corr(self.shrinkage_k)
        }
    }

    fn active_weights_and_neff(&self, active_indices: &[usize]) -> (Vec<f64>, f64) {
        let mut raw_weights = Vec::with_capacity(active_indices.len());
        let total_bankroll: f64 = active_indices.iter().map(|&idx| self.bankrolls[idx]).sum();

        for &i in active_indices {
            let pos_corr_sum: f64 = active_indices
                .iter()
                .filter(|&&j| j != i)
                .map(|&j| self.rho_hat(i, j).max(0.0))
                .sum();
            let w_i = self.bankrolls[i] / (1.0 + self.corr_penalty * pos_corr_sum);
            raw_weights.push(w_i);
        }

        let mut denom_neff = 0.0;
        for &i in active_indices {
            let u_i = self.bankrolls[i] / total_bankroll;
            for &j in active_indices {
                let u_j = self.bankrolls[j] / total_bankroll;
                denom_neff += u_i * u_j * self.rho_hat(i, j).max(0.0);
            }
        }
        let effective_n = if denom_neff > 0.0 {
            1.0 / denom_neff
        } else {
            active_indices.len() as f64
        };
        (raw_weights, effective_n)
    }

    /// Aggregate active judge predictions into a correlation-discounted LMSR consensus quote.
    pub fn quote(
        &mut self,
        market_id: impl Into<String>,
        predictions: &BTreeMap<String, f64>,
    ) -> Result<Consensus, BrierbookError> {
        let market_id = market_id.into();
        if market_id.trim().is_empty() {
            return Err(BrierbookError::EmptyMarketId);
        }
        if self.settled_markets.contains(&market_id) {
            return Err(BrierbookError::MarketAlreadySettled(market_id));
        }
        if predictions.is_empty() {
            return Err(BrierbookError::EmptyPredictions(market_id));
        }

        let mut active_indices = Vec::with_capacity(predictions.len());
        let mut raw_probs = Vec::with_capacity(predictions.len());
        let mut clipped_probs = Vec::with_capacity(predictions.len());

        for (judge_id, &prob) in predictions {
            let Some(&idx) = self.judge_index.get(judge_id) else {
                return Err(BrierbookError::UnknownJudge(judge_id.clone()));
            };
            if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
                return Err(BrierbookError::InvalidProbability {
                    judge: judge_id.clone(),
                    value: prob,
                });
            }
            active_indices.push(idx);
            raw_probs.push(prob);
            clipped_probs.push(prob.clamp(PROB_EPS, 1.0 - PROB_EPS));
        }

        // Canonicalize active order by registered judge index for exact summation determinism.
        let mut order: Vec<usize> = (0..active_indices.len()).collect();
        order.sort_by_key(|&k| active_indices[k]);
        let sorted_indices: Vec<usize> = order.iter().map(|&k| active_indices[k]).collect();
        let sorted_raw: Vec<f64> = order.iter().map(|&k| raw_probs[k]).collect();
        let sorted_clipped: Vec<f64> = order.iter().map(|&k| clipped_probs[k]).collect();

        let (raw_weights, effective_n) = self.active_weights_and_neff(&sorted_indices);
        let weight_sum: f64 = raw_weights.iter().sum();

        let mut weighted_logit_sum = 0.0;
        let mut norm_weights_map = BTreeMap::new();
        let mut active_entries = Vec::with_capacity(sorted_indices.len());
        let mut stakes = Vec::with_capacity(sorted_indices.len());

        for pos in 0..sorted_indices.len() {
            let idx = sorted_indices[pos];
            let w = raw_weights[pos];
            let cp = sorted_clipped[pos];
            weighted_logit_sum += w * logit(cp);
            norm_weights_map.insert(self.judge_ids[idx].clone(), w / weight_sum);
            active_entries.push((idx, sorted_raw[pos], cp, w));
            stakes.push((idx, self.kelly_fraction * w));
        }

        let theta_star = weighted_logit_sum / weight_sum;
        let p_market = sigmoid(theta_star);
        let q1 = 0.5 * self.liquidity_b * theta_star;
        let q0 = -q1;
        let cost = lmsr_cost(q0, q1, self.liquidity_b);
        let entropy = binary_entropy(p_market);

        self.open_markets.insert(
            market_id.clone(),
            OpenMarket {
                p_market,
                active_entries,
                q0,
                q1,
                stakes,
            },
        );

        Ok(Consensus {
            market_id,
            p_market,
            effective_n,
            weights: norm_weights_map,
            entropy,
            lmsr_cost: cost,
        })
    }

    /// Settle an open market against binary `outcome in {0, 1}`, updating bankrolls and residual correlations.
    pub fn settle(
        &mut self,
        market_id: &str,
        outcome: u8,
    ) -> Result<SettlementReport, BrierbookError> {
        if market_id.trim().is_empty() {
            return Err(BrierbookError::EmptyMarketId);
        }
        if outcome > 1 {
            return Err(BrierbookError::InvalidOutcome(outcome));
        }
        if self.settled_markets.contains(market_id) {
            return Err(BrierbookError::MarketAlreadySettled(market_id.to_owned()));
        }
        let Some(open) = self.open_markets.remove(market_id) else {
            return Err(BrierbookError::UnknownMarket(market_id.to_owned()));
        };

        let y = f64::from(outcome);
        let weight_sum: f64 = open.active_entries.iter().map(|e| e.3).sum();
        let mut raw_scores = Vec::with_capacity(open.active_entries.len());
        let mut s_bar = 0.0;

        for &(idx, raw_p, clipped_p, w) in &open.active_entries {
            let brier_loss = (raw_p - y).powi(2);
            let score = match self.scoring_rule {
                ScoringRule::Brier => -brier_loss,
                ScoringRule::Log => y * clipped_p.ln() + (1.0 - y) * (1.0 - clipped_p).ln(),
            };
            self.settled_counts[idx] += 1;
            self.cum_scores[idx] += score;
            self.cum_brier_losses[idx] += brier_loss;
            s_bar += (w / weight_sum) * score;
            raw_scores.push(score);
        }

        let mut scores_map = BTreeMap::new();
        for (&(idx, _, _, _), &s_i) in open.active_entries.iter().zip(raw_scores.iter()) {
            let updated = (self.bankrolls[idx] * (self.kelly_fraction * (s_i - s_bar)).exp())
                .max(self.bankroll_floor);
            self.bankrolls[idx] = updated;
            scores_map.insert(self.judge_ids[idx].clone(), s_i);
        }

        // Update pairwise residual correlations across all jointly participating pairs (lo < hi).
        let m = self.judge_ids.len();
        for a in 0..open.active_entries.len() {
            let (i, raw_pi, _, _) = open.active_entries[a];
            let ri = raw_pi - y;
            for b in (a + 1)..open.active_entries.len() {
                let (j, raw_pj, _, _) = open.active_entries[b];
                let rj = raw_pj - y;
                let (lo, hi, r_lo, r_hi) = if i < j {
                    (i, j, ri, rj)
                } else {
                    (j, i, rj, ri)
                };
                self.pair_moments[lo * m + hi].update(r_lo, r_hi);
            }
        }

        self.settled_markets.insert(market_id.to_owned());

        let mut bankrolls_map = BTreeMap::new();
        for (idx, id) in self.judge_ids.iter().enumerate() {
            bankrolls_map.insert(id.clone(), self.bankrolls[idx]);
        }

        let pm_clipped = open.p_market.clamp(PROB_EPS, 1.0 - PROB_EPS);
        let market_brier_loss = (open.p_market - y).powi(2);
        let market_log_loss = -(y * pm_clipped.ln() + (1.0 - y) * (1.0 - pm_clipped).ln());

        Ok(SettlementReport {
            market_id: market_id.to_owned(),
            outcome,
            p_market: open.p_market,
            scores: scores_map,
            bankrolls: bankrolls_map,
            market_brier_loss,
            market_log_loss,
        })
    }

    /// Return current [`JudgeStats`] for every registered judge.
    #[must_use]
    pub fn judge_stats(&self) -> BTreeMap<String, JudgeStats> {
        let all_indices: Vec<usize> = (0..self.judge_ids.len()).collect();
        let (eff_weights, _) = self.active_weights_and_neff(&all_indices);
        let mut out = BTreeMap::new();
        for (idx, id) in self.judge_ids.iter().enumerate() {
            let n = self.settled_counts[idx];
            let mean_brier = if n > 0 {
                self.cum_brier_losses[idx] / (n as f64)
            } else {
                0.0
            };
            out.insert(
                id.clone(),
                JudgeStats {
                    judge_id: id.clone(),
                    bankroll: self.bankrolls[idx],
                    markets_settled: n,
                    cumulative_score: self.cum_scores[idx],
                    mean_brier_loss: mean_brier,
                    effective_weight: eff_weights[idx],
                },
            );
        }
        out
    }

    /// Inspect shrunk residual correlation `rho_hat_{i,j}` between two registered judges.
    pub fn residual_correlation(
        &self,
        judge_a: &str,
        judge_b: &str,
    ) -> Result<f64, BrierbookError> {
        let Some(&i) = self.judge_index.get(judge_a) else {
            return Err(BrierbookError::UnknownJudge(judge_a.to_owned()));
        };
        let Some(&j) = self.judge_index.get(judge_b) else {
            return Err(BrierbookError::UnknownJudge(judge_b.to_owned()));
        };
        Ok(self.rho_hat(i, j))
    }
}

/// Compute Prelec (2004) Bayesian Truth Serum scores and option rankings.
pub fn score_bts(
    reports: &[usize],
    peer_predictions: &[Vec<f64>],
) -> Result<BtsResult, BrierbookError> {
    let n = reports.len();
    if n < 2 || n != peer_predictions.len() {
        return Err(BrierbookError::InvalidBtsShape {
            reports: n,
            preds: peer_predictions.len(),
        });
    }
    let k = peer_predictions[0].len();
    if k < 2 {
        return Err(BrierbookError::InvalidBtsOptionCount(k));
    }

    let mut counts = vec![0_usize; k];
    for (r, &choice) in reports.iter().enumerate() {
        if choice >= k {
            return Err(BrierbookError::InvalidBtsReport {
                judge: r,
                report: choice,
                k,
            });
        }
        counts[choice] += 1;
    }

    let mut clipped_preds = Vec::with_capacity(n);
    for (r, row) in peer_predictions.iter().enumerate() {
        if row.len() != k {
            return Err(BrierbookError::InvalidBtsPrediction { judge: r, k });
        }
        let mut raw_sum = 0.0;
        for &val in row {
            if !val.is_finite() || val < 0.0 {
                return Err(BrierbookError::InvalidBtsPrediction { judge: r, k });
            }
            raw_sum += val;
        }
        if (raw_sum - 1.0).abs() > SIMPLEX_TOL {
            return Err(BrierbookError::InvalidBtsPrediction { judge: r, k });
        }
        let clipped_row: Vec<f64> = row.iter().map(|&v| v.max(PROB_EPS)).collect();
        let clip_sum: f64 = clipped_row.iter().sum();
        let norm_row: Vec<f64> = clipped_row.into_iter().map(|v| v / clip_sum).collect();
        clipped_preds.push(norm_row);
    }

    let nf = n as f64;
    let kf = k as f64;
    let x_bar: Vec<f64> = counts
        .iter()
        .map(|&c| ((c as f64) + PROB_EPS) / (nf + kf * PROB_EPS))
        .collect();
    let log_x_bar: Vec<f64> = x_bar.iter().map(|&x| x.ln()).collect();

    // Geometric mean predictions stabilized in log-space via log-sum-exp.
    let mut mean_log_y = vec![0.0; k];
    for row in &clipped_preds {
        for (opt, &val) in row.iter().enumerate() {
            mean_log_y[opt] += val.ln() / nf;
        }
    }
    let lse_y = log_sum_exp(&mean_log_y);
    let log_y_bar: Vec<f64> = mean_log_y.into_iter().map(|ly| ly - lse_y).collect();

    let mut information_scores = Vec::with_capacity(n);
    let mut prediction_scores = Vec::with_capacity(n);
    let mut judge_scores = Vec::with_capacity(n);
    let mut option_score_sums = vec![0.0; k];

    for r in 0..n {
        let c_r = reports[r];
        let info = log_x_bar[c_r] - log_y_bar[c_r];
        let pred: f64 = (0..k)
            .map(|opt| x_bar[opt] * (clipped_preds[r][opt].ln() - log_x_bar[opt]))
            .sum();
        let total = info + pred;
        information_scores.push(info);
        prediction_scores.push(pred);
        judge_scores.push(total);
        option_score_sums[c_r] += total;
    }

    let mut option_scores = vec![f64::NEG_INFINITY; k];
    let mut winning_option = 0_usize;
    let mut best_tuple = (f64::NEG_INFINITY, 0_usize);

    for opt in 0..k {
        if counts[opt] > 0 {
            let mean_opt = option_score_sums[opt] / (counts[opt] as f64);
            option_scores[opt] = mean_opt;
            // Deterministic tie-break: higher mean score, then higher endorsement count, then lower index.
            if (mean_opt - best_tuple.0).abs() <= 1e-13 {
                if counts[opt] > best_tuple.1 {
                    best_tuple = (mean_opt, counts[opt]);
                    winning_option = opt;
                }
            } else if mean_opt > best_tuple.0 {
                best_tuple = (mean_opt, counts[opt]);
                winning_option = opt;
            }
        }
    }

    Ok(BtsResult {
        judge_scores,
        information_scores,
        prediction_scores,
        option_scores,
        winning_option,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sybil_clones_discounted_in_effective_n_and_consensus() {
        let mut judges = vec!["calibrated".to_owned()];
        for c in 0..6 {
            judges.push(format!("clone_{c}"));
        }

        // Use kelly_fraction = 0.0 first to isolate pure correlation discounting at fixed bankrolls.
        let mut market = Market::new(
            judges.clone(),
            100.0,
            50.0,
            0.0,
            1.0,
            2.0,
            1.0,
            ScoringRule::Brier,
        )
        .unwrap();

        // Settle 48 markets where clones share an identical blind spot on half the instances
        // while calibrated errs independently on the complementary instances.
        for m in 0..48 {
            let (y, p_cal, p_clone) = match m % 4 {
                0 => (1_u8, 0.98, 0.10),
                1 => (1_u8, 0.62, 0.95),
                2 => (0_u8, 0.02, 0.90),
                _ => (0_u8, 0.38, 0.05),
            };
            let mut preds = BTreeMap::new();
            preds.insert("calibrated".to_owned(), p_cal);
            for c in 0..6 {
                preds.insert(format!("clone_{c}"), p_clone);
            }
            let mid = format!("m_{m}");
            market.quote(&mid, &preds).unwrap();
            market.settle(&mid, y).unwrap();
        }

        let mut test_preds = BTreeMap::new();
        test_preds.insert("calibrated".to_owned(), 0.15);
        for c in 0..6 {
            test_preds.insert(format!("clone_{c}"), 0.85);
        }
        let consensus = market.quote("final_probe", &test_preds).unwrap();

        // Without discounting, 6 clones at 0.85 vs 1 judge at 0.15 would yield p ~ 0.775 and N_eff = 7.
        // With correlation discounting alone (even at kelly_fraction = 0), N_eff drops near ~2
        // and clones cannot linearly swamp the independent judge.
        assert!(
            consensus.effective_n < 2.2,
            "effective_n={}",
            consensus.effective_n
        );
        assert!(consensus.p_market < 0.62, "p_market={}", consensus.p_market);
    }

    #[test]
    fn calibrated_judge_strictly_out_earns_overconfident_judge() {
        let judges = vec!["calibrated".to_owned(), "overconfident".to_owned()];
        let mut market =
            Market::new(judges, 100.0, 50.0, 0.35, 1.0, 10.0, 1.0, ScoringRule::Log).unwrap();

        // True probability is 0.65: run 200 markets with exact 65% outcome frequency.
        for m in 0..200 {
            let y: u8 = if (m * 13) % 20 < 13 { 1 } else { 0 };
            let mut preds = BTreeMap::new();
            preds.insert("calibrated".to_owned(), 0.65);
            preds.insert("overconfident".to_owned(), 0.98);
            let mid = format!("trial_{m}");
            market.quote(&mid, &preds).unwrap();
            market.settle(&mid, y).unwrap();
        }

        let stats = market.judge_stats();
        assert!(stats["calibrated"].bankroll > stats["overconfident"].bankroll * 3.0);
    }

    #[test]
    fn bts_ranks_surprisingly_common_minority_first() {
        // 8 majority judges report option 0 and over-predict consensus [0.95, 0.05].
        // 2 minority experts report option 1 and accurately predict empirical split [0.80, 0.20].
        let mut reports = vec![0_usize; 8];
        reports.extend([1_usize, 1_usize]);

        let mut preds = vec![vec![0.95, 0.05]; 8];
        preds.push(vec![0.80, 0.20]);
        preds.push(vec![0.80, 0.20]);

        let res = score_bts(&reports, &preds).unwrap();
        assert_eq!(res.winning_option, 1);
        assert!(res.option_scores[1] > res.option_scores[0]);
        assert!(res.judge_scores[8] > res.judge_scores[0]);
    }
}
