#![forbid(unsafe_code)]
#![warn(missing_docs)]
//! Correlation-discounted & Cholesky-precision LMSR forecasting market, log-odds extremization,
//! EWMA drift forgetting, and Prelec / Witkowski–Parkes Bayesian Truth Serum aggregators.
//!
//! `brierbook` aggregates multi-judge probabilistic forecasts via wealth-weighted,
//! residual-correlation-discounted (row-sum or exact Cholesky precision) log-odds LMSR
//! equilibrium, settles bankrolls with strictly proper scoring rules (`brier`, `log`), and
//! implements both Prelec (2004) Bayesian Truth Serum (`score_bts`) and Witkowski & Parkes (2012)
//! small-council Robust Bayesian Truth Serum (`score_rbts`).
//!
//! # Install
//!
//! ```sh
//! cargo add brierbook
//! ```
//!
//! Python bindings are available via `pip install brierbook` (`import brierbook`).
//!
//! # Quickstart
//!
//! ```rust
//! use std::collections::BTreeMap;
//! use brierbook::{score_bts, score_rbts, Market, ScoringRule};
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
//!
//! let rbts = score_rbts(&[0, 0, 1], &[vec![0.9, 0.1], vec![0.9, 0.1], vec![0.65, 0.35]]).unwrap();
//! assert_eq!(rbts.winning_option, 1);
//! ```

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

const PROB_EPS: f64 = 1e-6;
const SIMPLEX_TOL: f64 = 1e-4;
const DEFAULT_MAX_SETTLED_HISTORY: usize = 100_000;
const SNAP_BRIERBOOK: &[u8; 4] = b"BB02";
const SNAP_CAT_BRIERBOOK: &[u8; 4] = b"BC03";

/// Errors returned by `brierbook` constructors, market operations, and BTS/RBTS scoring.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum BrierbookError {
    #[error("judges list must be non-empty")]
    /// The judge list is empty.
    EmptyJudges,
    #[error("judge id must be non-empty")]
    /// A judge id is empty or only whitespace.
    EmptyJudgeId,
    #[error("duplicate judge id: '{0}'")]
    /// Two judges share this id.
    DuplicateJudge(String),
    #[error("unknown judge id: '{0}'")]
    /// This id does not name a registered judge.
    UnknownJudge(String),
    #[error("invalid initial_bankroll: {0} (must be finite and > 0)")]
    /// `initial_bankroll` is not finite and positive. Holds the value.
    InvalidInitialBankroll(f64),
    #[error("invalid liquidity_b: {0} (must be finite and > 0)")]
    /// `liquidity_b` is not finite and positive. Holds the value.
    InvalidLiquidity(f64),
    #[error("invalid kelly_fraction: {0} (must be finite and >= 0)")]
    /// `kelly_fraction` is negative or not finite. Holds the value.
    InvalidKellyFraction(f64),
    #[error("invalid corr_penalty: {0} (must be finite and >= 0)")]
    /// `corr_penalty` is negative or not finite. Holds the value.
    InvalidCorrPenalty(f64),
    #[error("invalid shrinkage_k: {0} (must be finite and >= 0)")]
    /// `shrinkage_k` is negative or not finite. Holds the value.
    InvalidShrinkage(f64),
    #[error("invalid forgetting_factor: {0} (must be finite and in (0, 1])")]
    /// `forgetting_factor` is outside `(0, 1]` or not finite. Holds the value.
    InvalidForgettingFactor(f64),
    #[error("invalid extremization: {0} (must be finite and > 0)")]
    /// `extremization` is not finite and positive. Holds the value.
    InvalidExtremization(f64),
    #[error("invalid bankroll_floor: {floor} for initial_bankroll {initial} (must satisfy 0 < floor <= initial)")]
    /// `bankroll_floor` (`floor`) is not in `(0, initial]`, where `initial` is `initial_bankroll`.
    InvalidBankrollFloor {
        /// Bankroll floor given.
        floor: f64,
        /// Initial bankroll given.
        initial: f64,
    },
    #[error("invalid scoring_rule: '{0}' (expected 'brier' or 'log')")]
    /// A scoring rule name other than `brier` or `log`. Holds the name.
    InvalidScoringRule(String),
    #[error("market_id must be non-empty")]
    /// A market id is empty or only whitespace.
    EmptyMarketId,
    #[error("predictions map for market '{0}' must be non-empty")]
    /// A quote for this market id carried no predictions.
    EmptyPredictions(String),
    #[error("invalid prediction probability for judge '{judge}': {value} (must be finite and in [0, 1])")]
    /// Judge `judge` gave the probability `value`, which is not finite or not in `[0, 1]`.
    InvalidProbability {
        /// Judge id.
        judge: String,
        /// Probability value given.
        value: f64,
    },
    #[error("market '{0}' is already settled")]
    /// This market id has already been settled.
    MarketAlreadySettled(String),
    #[error("unknown open market '{0}'")]
    /// No open market has this id.
    UnknownMarket(String),
    #[error("invalid outcome: {0} (must be 0 or 1)")]
    /// A binary outcome other than 0 or 1. Holds the value.
    InvalidOutcome(u8),
    #[error("categorical market requires n_outcomes >= 2 (got {0})")]
    /// A categorical market was asked for fewer than 2 outcomes. Holds the count.
    InvalidOutcomeCount(usize),
    #[error("invalid categorical outcome: {outcome} (must be < {n_outcomes})")]
    /// A categorical outcome `outcome` is not below `n_outcomes`.
    InvalidCategoricalOutcome {
        /// Realized outcome index given.
        outcome: usize,
        /// Number of outcomes configured on the market.
        n_outcomes: usize,
    },
    #[error("invalid probability simplex for judge '{judge}' (must have length {expected_k}, finite in [0, 1], summing to 1)")]
    /// Judge `judge` gave a forecast that is not a probability vector of length `expected_k`.
    InvalidSimplex {
        /// Judge id.
        judge: String,
        /// Expected simplex length `K`.
        expected_k: usize,
    },
    #[error("BTS requires at least 2 judges (RBTS requires >= 3) and matching lengths (got reports={reports}, preds={preds})")]
    /// Too few judges for the truth serum (2 for BTS, 3 for RBTS), or `reports` and `preds` differ in length.
    InvalidBtsShape {
        /// Length of `reports`.
        reports: usize,
        /// Length of `peer_predictions`.
        preds: usize,
    },
    #[error("BTS requires at least 2 options (got {0})")]
    /// A truth serum question has fewer than 2 options. Holds the count.
    InvalidBtsOptionCount(usize),
    #[error("BTS report at judge {judge} out of range: {report} >= {k}")]
    /// Judge `judge` reported option `report`, which is not below the option count `k`.
    InvalidBtsReport {
        /// Index of the judge.
        judge: usize,
        /// The option it reported.
        report: usize,
        /// Number of options.
        k: usize,
    },
    #[error("BTS peer prediction at judge {judge} is invalid (length must be {k}, finite >= 0, summing to 1)")]
    /// Judge `judge` gave a peer prediction that is not a probability vector of length `k`.
    InvalidBtsPrediction {
        /// Index of the judge.
        judge: usize,
        /// Expected option count `K`.
        k: usize,
    },
    #[error("invalid or corrupted binary snapshot: {0}")]
    /// Bytes passed to `from_bytes` could not be decoded. Holds the reason.
    InvalidSnapshot(&'static str),
}

/// Strictly proper scoring rule for market settlement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoringRule {
    /// Quadratic score, the negative squared error. `"brier"` in Python.
    Brier,
    /// Logarithmic score, the log of the probability given to the outcome. `"log"` in Python.
    Log,
}

impl ScoringRule {
    #[must_use]
    /// The rule's name as used in Python, `"brier"` or `"log"`.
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

#[inline]
fn sigmoid(theta: f64) -> f64 {
    if theta >= 0.0 {
        1.0 / (1.0 + (-theta).exp())
    } else {
        let e = theta.exp();
        e / (1.0 + e)
    }
}

#[inline]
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

/// Solve an `n x n` SPD linear system `A * x = b` via pure-Rust Cholesky `L * L^T = A`.
/// Returns `None` if `A` fails numerical positive-definiteness (allowing fallback).
fn solve_spd_cholesky(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-12 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    // Forward substitution: L * y = b
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * y[k];
        }
        y[i] = s / l[i * n + i];
    }

    // Backward substitution: L^T * x = y
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k * n + i] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
    Some(x)
}

/// Aggregated market quote returned by [`Market::quote`] and [`Market::submit_forecast`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Consensus {
    /// The question id.
    pub market_id: String,
    /// Consensus probability of outcome 1, in `(0, 1)`.
    pub p_market: f64,
    /// How many independent judges the active judges are worth, given their bankroll shares and positive residual correlations.
    pub effective_n: f64,
    /// Each active judge's share of the pooling weight. The shares sum to 1.
    pub weights: BTreeMap<String, f64>,
    /// Shannon entropy of `p_market`, in nats.
    pub entropy: f64,
    /// LMSR cost at the consensus log odds, with liquidity `liquidity_b`.
    pub lmsr_cost: f64,
}

/// Realized settlement summary returned by [`Market::settle`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SettlementReport {
    /// The question id.
    pub market_id: String,
    /// The settled outcome, 0 or 1.
    pub outcome: u8,
    /// The consensus probability that was quoted before settlement.
    pub p_market: f64,
    /// Each judge's score on this question under the market's scoring rule. Only judges that forecast it appear.
    pub scores: BTreeMap<String, f64>,
    /// Every judge's bankroll after the update.
    pub bankrolls: BTreeMap<String, f64>,
    /// Squared error of `p_market`.
    pub market_brier_loss: f64,
    /// Log loss of `p_market`.
    pub market_log_loss: f64,
}

/// Per-judge standing and historical performance statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JudgeStats {
    /// The judge id.
    pub judge_id: String,
    /// Current bankroll.
    pub bankroll: f64,
    /// Number of settled questions this judge forecast.
    pub markets_settled: usize,
    /// Sum of this judge's scores over those questions.
    pub cumulative_score: f64,
    /// Mean squared error of this judge's settled forecasts.
    pub mean_brier_loss: f64,
    /// The judge's unnormalized pooling weight if every judge forecast now, its bankroll divided by 1 plus `corr_penalty` times its positive residual correlations with the others.
    pub effective_weight: f64,
}

/// Number of equal-width reliability bins in a [`CalibrationReport`].
pub const CALIBRATION_BINS: usize = 10;

/// One reliability bin of a [`CalibrationReport`]: the forecasts
/// that fell in `[lower, upper)` (the last bin also holds 1.0), how
/// many there were, their mean stated probability, and how often
/// the outcome actually occurred. The means are `None` for an
/// empty bin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationBinReport {
    /// Lower edge of the bin.
    pub lower: f64,
    /// Upper edge of the bin.
    pub upper: f64,
    /// Number of forecasts in the bin.
    pub count: f64,
    /// Mean forecast in the bin, `None` when it is empty.
    pub mean_forecast: Option<f64>,
    /// Share of the bin's forecasts whose outcome occurred, `None` when it is empty.
    pub observed_frequency: Option<f64>,
}

/// Per-judge calibration report: reliability bins over every
/// settled forecast the judge has made, plus the expected and
/// maximum calibration errors. For the binary [`Market`] each
/// settled market contributes one observation (stated probability
/// vs realized outcome); for [`CategoricalMarket`] each settled
/// market contributes one observation per class (stated class
/// probability vs the class indicator), the standard per-class
/// pooling. `ece` is the count-weighted mean absolute gap between
/// mean forecast and observed frequency across nonempty bins;
/// `mce` is the largest single-bin gap. A judge with no settled
/// forecasts reports zero observations and zero errors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationReport {
    /// The judge id.
    pub judge_id: String,
    /// The ten reliability bins, lowest first.
    pub bins: Vec<CalibrationBinReport>,
    /// Total observations across the bins.
    pub observations: f64,
    /// Expected calibration error.
    pub ece: f64,
    /// Maximum calibration error over nonempty bins.
    pub mce: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
struct CalBin {
    count: f64,
    forecast_sum: f64,
    outcome_sum: f64,
}

/// Output of Prelec (2004) [`score_bts`] and Witkowski–Parkes (2012) [`score_rbts`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BtsResult {
    /// Each judge's total score, information plus prediction.
    pub judge_scores: Vec<f64>,
    /// Each judge's information score, which rewards an answer that is more common than predicted.
    pub information_scores: Vec<f64>,
    /// Each judge's prediction score, which rewards predicting the actual answer shares.
    pub prediction_scores: Vec<f64>,
    /// Mean total score of the judges who picked each option. An option nobody picked gets negative infinity.
    pub option_scores: Vec<f64>,
    /// The option with the highest score. A tie within 1e-13 goes to the option more judges picked, then to the lower index.
    pub winning_option: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct PairMoments {
    eff_n: f64,
    mean_i: f64,
    mean_j: f64,
    m2_i: f64,
    m2_j: f64,
    cov_ij: f64,
}

impl PairMoments {
    fn update(&mut self, ri: f64, rj: f64, forgetting_factor: f64) {
        let next_n = forgetting_factor * self.eff_n + 1.0;
        let dx = ri - self.mean_i;
        let dy = rj - self.mean_j;
        let alpha = 1.0 / next_n;
        self.mean_i += alpha * dx;
        self.mean_j += alpha * dy;
        let dx2 = ri - self.mean_i;
        let dy2 = rj - self.mean_j;
        self.m2_i = forgetting_factor * self.m2_i + dx * dx2;
        self.m2_j = forgetting_factor * self.m2_j + dy * dy2;
        self.cov_ij = forgetting_factor * self.cov_ij + dx * dy2;
        self.eff_n = next_n;
    }

    /// Centered Welford update for vector residuals (the
    /// categorical market's per-class residual vectors), with the
    /// running means carried externally in `mean_i` / `mean_j`
    /// because they are vectors. This is exactly the scalar
    /// [`PairMoments::update`] recursion applied componentwise and
    /// accumulated as dot products, so at K = 2 (where a categorical
    /// residual vector is `(-r, r)` for the binary residual `r`)
    /// the moments are exactly twice the binary ones and
    /// [`PairMoments::shrunk_corr`] agrees with the binary market's
    /// to within rounding (the quote path's simplex normalization
    /// perturbs inputs by about an ulp; the agreement is asserted
    /// at 1e-12 in the oracle suite).
    fn update_vectors(
        &mut self,
        ri: &[f64],
        rj: &[f64],
        mean_i: &mut [f64],
        mean_j: &mut [f64],
        forgetting_factor: f64,
    ) {
        debug_assert_eq!(ri.len(), rj.len());
        debug_assert_eq!(ri.len(), mean_i.len());
        debug_assert_eq!(ri.len(), mean_j.len());
        let next_n = forgetting_factor * self.eff_n + 1.0;
        let alpha = 1.0 / next_n;
        let mut dot_m2_i = 0.0;
        let mut dot_m2_j = 0.0;
        let mut dot_cov = 0.0;
        for c in 0..ri.len() {
            let dx = ri[c] - mean_i[c];
            let dy = rj[c] - mean_j[c];
            mean_i[c] += alpha * dx;
            mean_j[c] += alpha * dy;
            let dx2 = ri[c] - mean_i[c];
            let dy2 = rj[c] - mean_j[c];
            dot_m2_i += dx * dx2;
            dot_m2_j += dy * dy2;
            dot_cov += dx * dy2;
        }
        self.m2_i = forgetting_factor * self.m2_i + dot_m2_i;
        self.m2_j = forgetting_factor * self.m2_j + dot_m2_j;
        self.cov_ij = forgetting_factor * self.cov_ij + dot_cov;
        self.eff_n = next_n;
    }

    fn shrunk_corr(&self, shrinkage_k: f64) -> f64 {
        if self.eff_n < 1.5 || self.m2_i <= 1e-24 || self.m2_j <= 1e-24 {
            return 0.0;
        }
        let raw_corr = (self.cov_ij / (self.m2_i * self.m2_j).sqrt()).clamp(-1.0, 1.0);
        let shrink = if self.eff_n + shrinkage_k > 0.0 {
            self.eff_n / (self.eff_n + shrinkage_k)
        } else {
            1.0
        };
        shrink * raw_corr
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct OpenMarket {
    p_market: f64,
    raw_forecasts: BTreeMap<usize, f64>, // judge_idx -> raw_p
    active_entries: Vec<(usize, f64, f64, f64)>, // (judge_idx, raw_p, clipped_p, raw_weight)
}

/// Correlation-discounted LMSR forecasting market with optional Cholesky precision pooling,
/// log-odds extremization, EWMA forgetting, and bounded idempotency history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Market {
    judge_ids: Vec<String>,
    judge_index: HashMap<String, usize>,
    bankrolls: Vec<f64>,
    settled_counts: Vec<usize>,
    cum_scores: Vec<f64>,
    cum_brier_losses: Vec<f64>,
    #[serde(default)]
    calibration: Vec<[CalBin; CALIBRATION_BINS]>,
    pair_moments: Vec<PairMoments>,
    liquidity_b: f64,
    kelly_fraction: f64,
    corr_penalty: f64,
    shrinkage_k: f64,
    bankroll_floor: f64,
    scoring_rule: ScoringRule,
    forgetting_factor: f64,
    extremization: f64,
    use_cholesky: bool,
    max_settled_history: usize,
    open_markets: HashMap<String, OpenMarket>,
    settled_markets: HashSet<String>,
    settled_fifo: VecDeque<String>,
}

impl Market {
    /// Construct a new [`Market`] with standard stationary settings.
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
        Self::with_options(
            judges,
            initial_bankroll,
            liquidity_b,
            kelly_fraction,
            corr_penalty,
            shrinkage_k,
            bankroll_floor,
            scoring_rule,
            1.0,
            1.0,
            false,
            DEFAULT_MAX_SETTLED_HISTORY,
        )
    }

    /// Construct a [`Market`] with explicit EWMA `forgetting_factor`, log-odds `extremization`,
    /// `use_cholesky` precision decorrelation, and `max_settled_history` LRU cap.
    #[allow(clippy::too_many_arguments)]
    pub fn with_options(
        judges: Vec<String>,
        initial_bankroll: f64,
        liquidity_b: f64,
        kelly_fraction: f64,
        corr_penalty: f64,
        shrinkage_k: f64,
        bankroll_floor: f64,
        scoring_rule: ScoringRule,
        forgetting_factor: f64,
        extremization: f64,
        use_cholesky: bool,
        max_settled_history: usize,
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
        if !forgetting_factor.is_finite() || forgetting_factor <= 0.0 || forgetting_factor > 1.0 {
            return Err(BrierbookError::InvalidForgettingFactor(forgetting_factor));
        }
        if !extremization.is_finite() || extremization <= 0.0 {
            return Err(BrierbookError::InvalidExtremization(extremization));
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
            calibration: vec![[CalBin::default(); CALIBRATION_BINS]; m],
            pair_moments: vec![PairMoments::default(); m * m],
            liquidity_b,
            kelly_fraction,
            corr_penalty,
            shrinkage_k,
            bankroll_floor,
            scoring_rule,
            forgetting_factor,
            extremization,
            use_cholesky,
            max_settled_history: max_settled_history.max(1),
            open_markets: HashMap::new(),
            settled_markets: HashSet::new(),
            settled_fifo: VecDeque::new(),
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

    fn row_sum_weights(&self, active_indices: &[usize]) -> Vec<f64> {
        let mut raw_weights = Vec::with_capacity(active_indices.len());
        for &i in active_indices {
            let pos_corr_sum: f64 = active_indices
                .iter()
                .filter(|&&j| j != i)
                .map(|&j| self.rho_hat(i, j).max(0.0))
                .sum();
            let w_i = self.bankrolls[i] / (1.0 + self.corr_penalty * pos_corr_sum);
            raw_weights.push(w_i);
        }
        raw_weights
    }

    fn active_weights_and_neff(&self, active_indices: &[usize]) -> (Vec<f64>, f64) {
        let k = active_indices.len();
        let total_bankroll: f64 = active_indices.iter().map(|&idx| self.bankrolls[idx]).sum();

        let raw_weights = if self.use_cholesky && k >= 2 && self.corr_penalty > 0.0 {
            // Regularized SPD correlation matrix R_reg = (1 - ridge)*R^+ + ridge*I
            // solving R_reg * w = bankrolls (non-negative clamped portfolio weights).
            let ridge = 0.05_f64;
            let scale_off =
                (1.0 - ridge) * (self.corr_penalty / (1.0 + self.corr_penalty - 1.0).max(1.0));
            let mut mat = vec![0.0_f64; k * k];
            let mut rhs = vec![0.0_f64; k];
            for r in 0..k {
                let i = active_indices[r];
                rhs[r] = self.bankrolls[i];
                mat[r * k + r] = 1.0;
                for c in (r + 1)..k {
                    let j = active_indices[c];
                    let cij = (scale_off * self.rho_hat(i, j).max(0.0)).clamp(0.0, 1.0 - ridge);
                    mat[r * k + c] = cij;
                    mat[c * k + r] = cij;
                }
            }
            if let Some(sol) = solve_spd_cholesky(&mat, &rhs, k) {
                let clamped: Vec<f64> = sol.into_iter().map(|w| w.max(1e-9)).collect();
                clamped
            } else {
                self.row_sum_weights(active_indices)
            }
        } else {
            self.row_sum_weights(active_indices)
        };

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
            k as f64
        };
        (raw_weights, effective_n)
    }

    fn compute_consensus_from_map(
        &mut self,
        market_id: String,
        raw_forecasts: BTreeMap<usize, f64>,
    ) -> Consensus {
        let sorted_indices: Vec<usize> = raw_forecasts.keys().copied().collect();
        let sorted_raw: Vec<f64> = sorted_indices.iter().map(|i| raw_forecasts[i]).collect();
        let sorted_clipped: Vec<f64> = sorted_raw
            .iter()
            .map(|&p| p.clamp(PROB_EPS, 1.0 - PROB_EPS))
            .collect();

        let (raw_weights, effective_n) = self.active_weights_and_neff(&sorted_indices);
        let weight_sum: f64 = raw_weights.iter().sum();

        let mut weighted_logit_sum = 0.0;
        let mut norm_weights_map = BTreeMap::new();
        let mut active_entries = Vec::with_capacity(sorted_indices.len());

        for pos in 0..sorted_indices.len() {
            let idx = sorted_indices[pos];
            let w = raw_weights[pos];
            let cp = sorted_clipped[pos];
            weighted_logit_sum += w * logit(cp);
            norm_weights_map.insert(self.judge_ids[idx].clone(), w / weight_sum);
            active_entries.push((idx, sorted_raw[pos], cp, w));
        }

        let theta_star = self.extremization * (weighted_logit_sum / weight_sum);
        let p_market = sigmoid(theta_star);
        let q1 = 0.5 * self.liquidity_b * theta_star;
        let q0 = -q1;
        let cost = lmsr_cost(q0, q1, self.liquidity_b);
        let entropy = binary_entropy(p_market);

        self.open_markets.insert(
            market_id.clone(),
            OpenMarket {
                p_market,
                raw_forecasts,
                active_entries,
            },
        );

        Consensus {
            market_id,
            p_market,
            effective_n,
            weights: norm_weights_map,
            entropy,
            lmsr_cost: cost,
        }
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

        let mut raw_forecasts = BTreeMap::new();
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
            raw_forecasts.insert(idx, prob);
        }

        Ok(self.compute_consensus_from_map(market_id, raw_forecasts))
    }

    /// Incrementally submit or update a single asynchronous judge's forecast on `market_id`,
    /// returning the updated live [`Consensus`].
    pub fn submit_forecast(
        &mut self,
        market_id: impl Into<String>,
        judge_id: &str,
        probability: f64,
    ) -> Result<Consensus, BrierbookError> {
        let market_id = market_id.into();
        if market_id.trim().is_empty() {
            return Err(BrierbookError::EmptyMarketId);
        }
        if self.settled_markets.contains(&market_id) {
            return Err(BrierbookError::MarketAlreadySettled(market_id));
        }
        let Some(&idx) = self.judge_index.get(judge_id) else {
            return Err(BrierbookError::UnknownJudge(judge_id.to_owned()));
        };
        if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
            return Err(BrierbookError::InvalidProbability {
                judge: judge_id.to_owned(),
                value: probability,
            });
        }
        let mut raw_forecasts = self
            .open_markets
            .remove(&market_id)
            .map(|om| om.raw_forecasts)
            .unwrap_or_default();
        raw_forecasts.insert(idx, probability);
        Ok(self.compute_consensus_from_map(market_id, raw_forecasts))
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
            self.record_calibration(idx, raw_p, y);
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

        let m = self.judge_ids.len();
        let ff = self.forgetting_factor;
        for (a, &(i, raw_pi, _, _)) in open.active_entries.iter().enumerate() {
            let ri = raw_pi - y;
            for &(j, raw_pj, _, _) in &open.active_entries[(a + 1)..] {
                let rj = raw_pj - y;
                let (lo, hi, r_lo, r_hi) = if i < j {
                    (i, j, ri, rj)
                } else {
                    (j, i, rj, ri)
                };
                self.pair_moments[lo * m + hi].update(r_lo, r_hi, ff);
            }
        }

        let mid_owned = market_id.to_owned();
        if self.settled_markets.len() >= self.max_settled_history {
            if let Some(oldest) = self.settled_fifo.pop_front() {
                self.settled_markets.remove(&oldest);
            }
        }
        self.settled_markets.insert(mid_owned.clone());
        self.settled_fifo.push_back(mid_owned.clone());

        let mut bankrolls_map = BTreeMap::new();
        for (idx, id) in self.judge_ids.iter().enumerate() {
            bankrolls_map.insert(id.clone(), self.bankrolls[idx]);
        }

        let pm_clipped = open.p_market.clamp(PROB_EPS, 1.0 - PROB_EPS);
        let market_brier_loss = (open.p_market - y).powi(2);
        let market_log_loss = -(y * pm_clipped.ln() + (1.0 - y) * (1.0 - pm_clipped).ln());

        Ok(SettlementReport {
            market_id: mid_owned,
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

    /// Record one settled (forecast, outcome) observation in judge
    /// `idx`'s calibration bins. Lifetime counts, like
    /// `cum_brier_losses`; the forgetting factor does not apply.
    fn record_calibration(&mut self, idx: usize, forecast: f64, outcome: f64) {
        if self.calibration.len() != self.judge_ids.len() {
            // A legacy serde restore may carry no bins; rebuild them
            // rather than index past the end.
            self.calibration = vec![[CalBin::default(); CALIBRATION_BINS]; self.judge_ids.len()];
        }
        let p = forecast.clamp(0.0, 1.0);
        let bin = ((p * CALIBRATION_BINS as f64) as usize).min(CALIBRATION_BINS - 1);
        let b = &mut self.calibration[idx][bin];
        b.count += 1.0;
        b.forecast_sum += p;
        b.outcome_sum += outcome;
    }

    /// Return the [`CalibrationReport`] for one registered judge.
    pub fn calibration_report(&self, judge_id: &str) -> Result<CalibrationReport, BrierbookError> {
        let Some(&idx) = self.judge_index.get(judge_id) else {
            return Err(BrierbookError::UnknownJudge(judge_id.to_owned()));
        };
        let empty = [CalBin::default(); CALIBRATION_BINS];
        let judge_bins = self.calibration.get(idx).unwrap_or(&empty);
        let mut bins = Vec::with_capacity(CALIBRATION_BINS);
        let mut total = 0.0;
        for (b, bin) in judge_bins.iter().enumerate() {
            total += bin.count;
            let (mean_forecast, observed_frequency) = if bin.count > 0.0 {
                (
                    Some(bin.forecast_sum / bin.count),
                    Some(bin.outcome_sum / bin.count),
                )
            } else {
                (None, None)
            };
            bins.push(CalibrationBinReport {
                lower: b as f64 / CALIBRATION_BINS as f64,
                upper: (b + 1) as f64 / CALIBRATION_BINS as f64,
                count: bin.count,
                mean_forecast,
                observed_frequency,
            });
        }
        let mut ece = 0.0;
        let mut mce = 0.0;
        if total > 0.0 {
            for bin in &bins {
                if let (Some(mf), Some(of)) = (bin.mean_forecast, bin.observed_frequency) {
                    let gap = (of - mf).abs();
                    ece += (bin.count / total) * gap;
                    if gap > mce {
                        mce = gap;
                    }
                }
            }
        }
        Ok(CalibrationReport {
            judge_id: judge_id.to_owned(),
            bins,
            observations: total,
            ece,
            mce,
        })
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

    /// Serialize full market ledger (bankrolls, correlation moments, and open quotes) to bytes.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(SNAP_BRIERBOOK);
        let put_u64 = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
        let put_f64 = |b: &mut Vec<u8>, v: f64| b.extend_from_slice(&v.to_le_bytes());
        let put_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };

        put_u64(&mut buf, self.judge_ids.len() as u64);
        for id in &self.judge_ids {
            put_str(&mut buf, id);
        }
        for &v in &self.bankrolls {
            put_f64(&mut buf, v);
        }
        for &c in &self.settled_counts {
            put_u64(&mut buf, c as u64);
        }
        for &v in &self.cum_scores {
            put_f64(&mut buf, v);
        }
        for &v in &self.cum_brier_losses {
            put_f64(&mut buf, v);
        }
        for pm in &self.pair_moments {
            put_f64(&mut buf, pm.eff_n);
            put_f64(&mut buf, pm.mean_i);
            put_f64(&mut buf, pm.mean_j);
            put_f64(&mut buf, pm.m2_i);
            put_f64(&mut buf, pm.m2_j);
            put_f64(&mut buf, pm.cov_ij);
        }
        put_f64(&mut buf, self.liquidity_b);
        put_f64(&mut buf, self.kelly_fraction);
        put_f64(&mut buf, self.corr_penalty);
        put_f64(&mut buf, self.shrinkage_k);
        put_f64(&mut buf, self.bankroll_floor);
        buf.push(match self.scoring_rule {
            ScoringRule::Brier => 0,
            ScoringRule::Log => 1,
        });
        put_f64(&mut buf, self.forgetting_factor);
        put_f64(&mut buf, self.extremization);
        buf.push(u8::from(self.use_cholesky));
        put_u64(&mut buf, self.max_settled_history as u64);

        put_u64(&mut buf, self.settled_fifo.len() as u64);
        for mid in &self.settled_fifo {
            put_str(&mut buf, mid);
        }

        // Canonicalize open_markets deterministically by market_id
        let mut open_keys: Vec<&String> = self.open_markets.keys().collect();
        open_keys.sort();
        put_u64(&mut buf, open_keys.len() as u64);
        for k in open_keys {
            let om = &self.open_markets[k];
            put_str(&mut buf, k);
            put_f64(&mut buf, om.p_market);
            put_u64(&mut buf, om.raw_forecasts.len() as u64);
            for (&j_idx, &rp) in &om.raw_forecasts {
                put_u64(&mut buf, j_idx as u64);
                put_f64(&mut buf, rp);
            }
            put_u64(&mut buf, om.active_entries.len() as u64);
            for &(j_idx, rp, cp, w) in &om.active_entries {
                put_u64(&mut buf, j_idx as u64);
                put_f64(&mut buf, rp);
                put_f64(&mut buf, cp);
                put_f64(&mut buf, w);
            }
        }
        // Trailing calibration section (0.4.0): per judge, per bin,
        // (count, forecast_sum, outcome_sum). Legacy snapshots end
        // after the open markets and restore with empty bins.
        for judge_bins in &self.calibration {
            for bin in judge_bins {
                put_f64(&mut buf, bin.count);
                put_f64(&mut buf, bin.forecast_sum);
                put_f64(&mut buf, bin.outcome_sum);
            }
        }
        buf
    }

    /// Restore a [`Market`] from bytes produced by [`Market::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BrierbookError> {
        if bytes.len() < 12 || &bytes[..4] != SNAP_BRIERBOOK {
            return Err(BrierbookError::InvalidSnapshot("bad magic header"));
        }
        let mut pos = 4_usize;
        let rd_u8 = |b: &[u8], p: &mut usize| -> Result<u8, BrierbookError> {
            if *p >= b.len() {
                return Err(BrierbookError::InvalidSnapshot("unexpected EOF"));
            }
            let v = b[*p];
            *p += 1;
            Ok(v)
        };
        let rd_u64 = |b: &[u8], p: &mut usize| -> Result<u64, BrierbookError> {
            if *p + 8 > b.len() {
                return Err(BrierbookError::InvalidSnapshot("unexpected EOF"));
            }
            let mut a = [0_u8; 8];
            a.copy_from_slice(&b[*p..*p + 8]);
            *p += 8;
            Ok(u64::from_le_bytes(a))
        };
        let rd_usize = |b: &[u8], p: &mut usize| -> Result<usize, BrierbookError> {
            usize::try_from(rd_u64(b, p)?).map_err(|_| BrierbookError::InvalidSnapshot("overflow"))
        };
        let rd_f64 = |b: &[u8], p: &mut usize| -> Result<f64, BrierbookError> {
            let v = f64::from_bits(rd_u64(b, p)?);
            if !v.is_finite() {
                return Err(BrierbookError::InvalidSnapshot("non-finite float"));
            }
            Ok(v)
        };
        let rd_str = |b: &[u8], p: &mut usize| -> Result<String, BrierbookError> {
            let len = rd_usize(b, p)?;
            if *p + len > b.len() {
                return Err(BrierbookError::InvalidSnapshot("unexpected EOF in string"));
            }
            let s = std::str::from_utf8(&b[*p..*p + len])
                .map_err(|_| BrierbookError::InvalidSnapshot("invalid UTF-8"))?
                .to_owned();
            *p += len;
            Ok(s)
        };

        let m = rd_usize(bytes, &mut pos)?;
        if m == 0 || m > 10_000 {
            return Err(BrierbookError::InvalidSnapshot("invalid judge count"));
        }
        if m.saturating_mul(32) > bytes.len().saturating_sub(pos) {
            return Err(BrierbookError::InvalidSnapshot(
                "judge count exceeds remaining bytes",
            ));
        }
        let mut judge_ids = Vec::with_capacity(m);
        let mut judge_index = HashMap::with_capacity(m);
        for idx in 0..m {
            let id = rd_str(bytes, &mut pos)?;
            if id.trim().is_empty() || judge_index.insert(id.clone(), idx).is_some() {
                return Err(BrierbookError::InvalidSnapshot("invalid judge id"));
            }
            judge_ids.push(id);
        }

        let mut bankrolls = Vec::with_capacity(m);
        for _ in 0..m {
            bankrolls.push(rd_f64(bytes, &mut pos)?);
        }
        let mut settled_counts = Vec::with_capacity(m);
        for _ in 0..m {
            settled_counts.push(rd_usize(bytes, &mut pos)?);
        }
        let mut cum_scores = Vec::with_capacity(m);
        for _ in 0..m {
            cum_scores.push(rd_f64(bytes, &mut pos)?);
        }
        let mut cum_brier_losses = Vec::with_capacity(m);
        for _ in 0..m {
            cum_brier_losses.push(rd_f64(bytes, &mut pos)?);
        }
        // Each pair-moment occupies exactly 48 wire bytes; a count
        // inconsistent with the remaining input is corrupt. (An
        // unchecked count here previously let a mutated snapshot
        // drive a multi-GB allocation attempt.)
        if (m as u128 * m as u128) * 48 > (bytes.len() - pos) as u128 {
            return Err(BrierbookError::InvalidSnapshot(
                "pair-moment count exceeds remaining bytes",
            ));
        }
        let mut pair_moments = Vec::with_capacity(m * m);
        for _ in 0..(m * m) {
            pair_moments.push(PairMoments {
                eff_n: rd_f64(bytes, &mut pos)?,
                mean_i: rd_f64(bytes, &mut pos)?,
                mean_j: rd_f64(bytes, &mut pos)?,
                m2_i: rd_f64(bytes, &mut pos)?,
                m2_j: rd_f64(bytes, &mut pos)?,
                cov_ij: rd_f64(bytes, &mut pos)?,
            });
        }
        let liquidity_b = rd_f64(bytes, &mut pos)?;
        let kelly_fraction = rd_f64(bytes, &mut pos)?;
        let corr_penalty = rd_f64(bytes, &mut pos)?;
        let shrinkage_k = rd_f64(bytes, &mut pos)?;
        let bankroll_floor = rd_f64(bytes, &mut pos)?;
        let scoring_rule = match rd_u8(bytes, &mut pos)? {
            0 => ScoringRule::Brier,
            1 => ScoringRule::Log,
            _ => return Err(BrierbookError::InvalidSnapshot("invalid scoring rule")),
        };
        let forgetting_factor = rd_f64(bytes, &mut pos)?;
        let extremization = rd_f64(bytes, &mut pos)?;
        let use_cholesky = match rd_u8(bytes, &mut pos)? {
            0 => false,
            1 => true,
            _ => return Err(BrierbookError::InvalidSnapshot("invalid bool")),
        };
        let max_settled_history = rd_usize(bytes, &mut pos)?.max(1);

        let n_settled = rd_usize(bytes, &mut pos)?;
        if n_settled > bytes.len() - pos {
            return Err(BrierbookError::InvalidSnapshot(
                "settled count exceeds remaining bytes",
            ));
        }
        let mut settled_fifo = VecDeque::with_capacity(n_settled);
        let mut settled_markets = HashSet::with_capacity(n_settled);
        for _ in 0..n_settled {
            let mid = rd_str(bytes, &mut pos)?;
            settled_markets.insert(mid.clone());
            settled_fifo.push_back(mid);
        }

        let n_open = rd_usize(bytes, &mut pos)?;
        if n_open > bytes.len() - pos {
            return Err(BrierbookError::InvalidSnapshot(
                "open-market count exceeds remaining bytes",
            ));
        }
        let mut open_markets = HashMap::with_capacity(n_open);
        for _ in 0..n_open {
            let mid = rd_str(bytes, &mut pos)?;
            let p_market = rd_f64(bytes, &mut pos)?;
            let nf = rd_usize(bytes, &mut pos)?;
            if nf > bytes.len() - pos {
                return Err(BrierbookError::InvalidSnapshot(
                    "forecast count exceeds remaining bytes",
                ));
            }
            let mut raw_forecasts = BTreeMap::new();
            for _ in 0..nf {
                let j_idx = rd_usize(bytes, &mut pos)?;
                if j_idx >= m {
                    return Err(BrierbookError::InvalidSnapshot("judge index out of range"));
                }
                let rp = rd_f64(bytes, &mut pos)?;
                raw_forecasts.insert(j_idx, rp);
            }
            let na = rd_usize(bytes, &mut pos)?;
            if na > bytes.len() - pos {
                return Err(BrierbookError::InvalidSnapshot(
                    "active-entry count exceeds remaining bytes",
                ));
            }
            let mut active_entries = Vec::with_capacity(na);
            for _ in 0..na {
                let j_idx = rd_usize(bytes, &mut pos)?;
                if j_idx >= m {
                    return Err(BrierbookError::InvalidSnapshot("judge index out of range"));
                }
                active_entries.push((
                    j_idx,
                    rd_f64(bytes, &mut pos)?,
                    rd_f64(bytes, &mut pos)?,
                    rd_f64(bytes, &mut pos)?,
                ));
            }
            open_markets.insert(
                mid,
                OpenMarket {
                    p_market,
                    raw_forecasts,
                    active_entries,
                },
            );
        }
        // Trailing calibration section (0.4.0), present only in
        // snapshots written by this version or later. The byte
        // budget is checked before the bins are allocated.
        let mut calibration = vec![[CalBin::default(); CALIBRATION_BINS]; m];
        if pos < bytes.len() {
            if (m as u128 * CALIBRATION_BINS as u128) * 24 > (bytes.len() - pos) as u128 {
                return Err(BrierbookError::InvalidSnapshot(
                    "calibration section exceeds remaining bytes",
                ));
            }
            for judge_bins in calibration.iter_mut() {
                for bin in judge_bins.iter_mut() {
                    bin.count = rd_f64(bytes, &mut pos)?;
                    bin.forecast_sum = rd_f64(bytes, &mut pos)?;
                    bin.outcome_sum = rd_f64(bytes, &mut pos)?;
                    // Every honestly recorded bin satisfies these:
                    // forecasts and outcomes lie in [0, 1], so each
                    // sum is bounded by the count, and a count past
                    // 2^53 cannot be an exact observation count.
                    if bin.count < 0.0
                        || bin.count > 9_007_199_254_740_992.0
                        || bin.forecast_sum < 0.0
                        || bin.forecast_sum > bin.count
                        || bin.outcome_sum < 0.0
                        || bin.outcome_sum > bin.count
                    {
                        return Err(BrierbookError::InvalidSnapshot(
                            "calibration bin out of range",
                        ));
                    }
                }
            }
        }
        if pos != bytes.len() {
            return Err(BrierbookError::InvalidSnapshot("trailing bytes"));
        }

        Ok(Self {
            judge_ids,
            judge_index,
            bankrolls,
            settled_counts,
            cum_scores,
            cum_brier_losses,
            calibration,
            pair_moments,
            liquidity_b,
            kelly_fraction,
            corr_penalty,
            shrinkage_k,
            bankroll_floor,
            scoring_rule,
            forgetting_factor,
            extremization,
            use_cholesky,
            max_settled_history,
            open_markets,
            settled_markets,
            settled_fifo,
        })
    }
}

struct ValidatedBts {
    k: usize,
    counts: Vec<usize>,
    clipped_preds: Vec<Vec<f64>>,
}

fn validate_bts_inputs(
    reports: &[usize],
    peer_predictions: &[Vec<f64>],
    min_judges: usize,
) -> Result<ValidatedBts, BrierbookError> {
    let n = reports.len();
    if n < min_judges || n != peer_predictions.len() {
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

    Ok(ValidatedBts {
        k,
        counts,
        clipped_preds,
    })
}

fn rank_bts_options(
    k: usize,
    counts: &[usize],
    reports: &[usize],
    information_scores: Vec<f64>,
    prediction_scores: Vec<f64>,
) -> BtsResult {
    let n = reports.len();
    let mut judge_scores = Vec::with_capacity(n);
    let mut option_score_sums = vec![0.0; k];

    for r in 0..n {
        let total = information_scores[r] + prediction_scores[r];
        judge_scores.push(total);
        option_score_sums[reports[r]] += total;
    }

    let mut option_scores = vec![f64::NEG_INFINITY; k];
    let mut winning_option = 0_usize;
    let mut best_tuple = (f64::NEG_INFINITY, 0_usize);

    for opt in 0..k {
        if counts[opt] > 0 {
            let mean_opt = option_score_sums[opt] / (counts[opt] as f64);
            option_scores[opt] = mean_opt;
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

    BtsResult {
        judge_scores,
        information_scores,
        prediction_scores,
        option_scores,
        winning_option,
    }
}

/// Compute Prelec (2004) Bayesian Truth Serum scores and option rankings (`N >= 2`).
pub fn score_bts(
    reports: &[usize],
    peer_predictions: &[Vec<f64>],
) -> Result<BtsResult, BrierbookError> {
    let ValidatedBts {
        k,
        counts,
        clipped_preds,
    } = validate_bts_inputs(reports, peer_predictions, 2)?;
    let n = reports.len();
    let nf = n as f64;
    let kf = k as f64;

    let x_bar: Vec<f64> = counts
        .iter()
        .map(|&c| ((c as f64) + PROB_EPS) / (nf + kf * PROB_EPS))
        .collect();
    let log_x_bar: Vec<f64> = x_bar.iter().map(|&x| x.ln()).collect();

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
    for (r, row_r) in clipped_preds.iter().enumerate() {
        let c_r = reports[r];
        let info = log_x_bar[c_r] - log_y_bar[c_r];
        let pred: f64 = row_r
            .iter()
            .enumerate()
            .map(|(opt, &val)| x_bar[opt] * (val.ln() - log_x_bar[opt]))
            .sum();
        information_scores.push(info);
        prediction_scores.push(pred);
    }

    Ok(rank_bts_options(
        k,
        &counts,
        reports,
        information_scores,
        prediction_scores,
    ))
}

/// Compute Witkowski & Parkes (2012) Robust Bayesian Truth Serum (`score_rbts`) for small
/// councils (`N >= 3`), for strict finite-sample incentive compatibility without a common prior.
/// For `N <= 16` each judge's scores are averaged over every ordered pair of distinct reference
/// and peer judges. Above 16, judge `i` is paired with reference `(i+1)%N` and peer `(i+2)%N`.
pub fn score_rbts(
    reports: &[usize],
    peer_predictions: &[Vec<f64>],
) -> Result<BtsResult, BrierbookError> {
    let ValidatedBts {
        k,
        counts,
        clipped_preds,
    } = validate_bts_inputs(reports, peer_predictions, 3)?;
    let n = reports.len();
    let kf = k as f64;

    let mut information_scores = vec![0.0; n];
    let mut prediction_scores = vec![0.0; n];

    if n <= 16 {
        let denom_pairs = ((n - 1) * (n - 2)) as f64;
        let denom_refs = (n - 1) as f64;
        for (i, row_i) in clipped_preds.iter().enumerate() {
            let mut info_sum = 0.0;
            let mut pred_sum = 0.0;
            for (j, row_j) in clipped_preds.iter().enumerate() {
                if j == i {
                    continue;
                }
                let mut p_ij = 0.0;
                for (opt, &y_ic) in row_i.iter().enumerate() {
                    let x_j = if reports[j] == opt { 1.0 } else { 0.0 };
                    p_ij -= (y_ic - x_j).powi(2);
                }
                pred_sum += p_ij / kf;

                for (m, &rep_m) in reports.iter().enumerate() {
                    if m == i || m == j {
                        continue;
                    }
                    let mut i_ijm = 0.0;
                    for (opt, &y_jc) in row_j.iter().enumerate() {
                        let delta = 0.5 * y_jc.min(1.0 - y_jc);
                        let y_prime = if reports[i] == opt {
                            y_jc + delta
                        } else {
                            y_jc - delta
                        };
                        let x_mc = if rep_m == opt { 1.0 } else { 0.0 };
                        i_ijm += (y_jc - x_mc).powi(2) - (y_prime - x_mc).powi(2);
                    }
                    info_sum += i_ijm / kf;
                }
            }
            information_scores[i] = info_sum / denom_pairs;
            prediction_scores[i] = pred_sum / denom_refs;
        }
    } else {
        for (i, row_i) in clipped_preds.iter().enumerate() {
            let j = (i + 1) % n;
            let m = (i + 2) % n;
            let row_j = &clipped_preds[j];
            let mut pred = 0.0;
            let mut info = 0.0;
            for (opt, (&y_ic, &y_jc)) in row_i.iter().zip(row_j.iter()).enumerate() {
                let x_jc = if reports[j] == opt { 1.0 } else { 0.0 };
                pred -= (y_ic - x_jc).powi(2);

                let delta = 0.5 * y_jc.min(1.0 - y_jc);
                let y_prime = if reports[i] == opt {
                    y_jc + delta
                } else {
                    y_jc - delta
                };
                let x_mc = if reports[m] == opt { 1.0 } else { 0.0 };
                info += (y_jc - x_mc).powi(2) - (y_prime - x_mc).powi(2);
            }
            information_scores[i] = info / kf;
            prediction_scores[i] = pred / kf;
        }
    }

    Ok(rank_bts_options(
        k,
        &counts,
        reports,
        information_scores,
        prediction_scores,
    ))
}

/// Multi-class consensus quote on the `K`-outcome probability simplex `\Delta^{K-1}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoricalConsensus {
    /// The question id.
    pub market_id: String,
    /// Consensus probability of each outcome. The entries sum to 1.
    pub probs: Vec<f64>,
    /// How many independent judges the active judges are worth.
    pub effective_n: f64,
    /// Each active judge's share of the pooling weight. The shares sum to 1.
    pub weights: BTreeMap<String, f64>,
    /// Shannon entropy of `probs`, in nats.
    pub entropy: f64,
    /// Multi-outcome LMSR cost at the consensus, with liquidity `liquidity_b`.
    pub lmsr_cost: f64,
}

/// Multi-class proper-scoring settlement report on `\Delta^{K-1}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoricalSettlement {
    /// The question id.
    pub market_id: String,
    /// The settled outcome index.
    pub outcome: usize,
    /// The consensus probabilities that were quoted before settlement.
    pub probs: Vec<f64>,
    /// Each judge's score on this question. Only judges that forecast it appear.
    pub scores: BTreeMap<String, f64>,
    /// Every judge's bankroll after the update.
    pub bankrolls: BTreeMap<String, f64>,
    /// Half the squared distance between `probs` and the outcome's indicator vector.
    pub market_brier_loss: f64,
    /// Negative log of the probability `probs` gave the outcome.
    pub market_log_loss: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct OpenCatMarket {
    probs: Vec<f64>,
    raw_forecasts: BTreeMap<usize, Vec<f64>>,
    active_entries: Vec<(usize, Vec<f64>, Vec<f64>, f64)>, // (judge_idx, norm_raw, clipped, raw_weight)
}

/// Multi-class correlation-discounted LMSR forecasting market on the `K`-outcome simplex `\Delta^{K-1}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoricalMarket {
    n_outcomes: usize,
    core: Market,
    open_cat: HashMap<String, OpenCatMarket>,
    /// Running residual-vector means per judge pair (indexed
    /// `lo * m + hi` like the core pair moments), the centering
    /// state for the categorical centered Welford update. The
    /// scalar moments themselves live in the core's pair moments,
    /// so weighting and `residual_correlation` see exactly the
    /// binary market's statistics.
    #[serde(default)]
    pair_residual_means: Vec<(Vec<f64>, Vec<f64>)>,
}

impl CategoricalMarket {
    /// Construct a stationary `K`-outcome [`CategoricalMarket`] (`n_outcomes >= 2`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        judges: Vec<String>,
        n_outcomes: usize,
        initial_bankroll: f64,
        liquidity_b: f64,
        kelly_fraction: f64,
        corr_penalty: f64,
        shrinkage_k: f64,
        bankroll_floor: f64,
        scoring_rule: ScoringRule,
    ) -> Result<Self, BrierbookError> {
        Self::with_options(
            judges,
            n_outcomes,
            initial_bankroll,
            liquidity_b,
            kelly_fraction,
            corr_penalty,
            shrinkage_k,
            bankroll_floor,
            scoring_rule,
            1.0,
            1.0,
            false,
            DEFAULT_MAX_SETTLED_HISTORY,
        )
    }

    /// Construct a `K`-outcome [`CategoricalMarket`] with explicit Cholesky, extremization, and EWMA options.
    #[allow(clippy::too_many_arguments)]
    pub fn with_options(
        judges: Vec<String>,
        n_outcomes: usize,
        initial_bankroll: f64,
        liquidity_b: f64,
        kelly_fraction: f64,
        corr_penalty: f64,
        shrinkage_k: f64,
        bankroll_floor: f64,
        scoring_rule: ScoringRule,
        forgetting_factor: f64,
        extremization: f64,
        use_cholesky: bool,
        max_settled_history: usize,
    ) -> Result<Self, BrierbookError> {
        if !(2..=10_000).contains(&n_outcomes) {
            return Err(BrierbookError::InvalidOutcomeCount(n_outcomes));
        }
        let m = judges.len();
        let core = Market::with_options(
            judges,
            initial_bankroll,
            liquidity_b,
            kelly_fraction,
            corr_penalty,
            shrinkage_k,
            bankroll_floor,
            scoring_rule,
            forgetting_factor,
            extremization,
            use_cholesky,
            max_settled_history,
        )?;
        Ok(Self {
            n_outcomes,
            core,
            open_cat: HashMap::new(),
            pair_residual_means: vec![(vec![0.0; n_outcomes], vec![0.0; n_outcomes]); m * m],
        })
    }

    #[must_use]
    /// Number of outcomes `K`.
    pub const fn n_outcomes(&self) -> usize {
        self.n_outcomes
    }

    fn validate_simplex(&self, judge_id: &str, vec_p: &[f64]) -> Result<Vec<f64>, BrierbookError> {
        if vec_p.len() != self.n_outcomes {
            return Err(BrierbookError::InvalidSimplex {
                judge: judge_id.to_owned(),
                expected_k: self.n_outcomes,
            });
        }
        let mut sum = 0.0_f64;
        for &v in vec_p {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(BrierbookError::InvalidSimplex {
                    judge: judge_id.to_owned(),
                    expected_k: self.n_outcomes,
                });
            }
            sum += v;
        }
        if (sum - 1.0).abs() > SIMPLEX_TOL || sum <= 0.0 {
            return Err(BrierbookError::InvalidSimplex {
                judge: judge_id.to_owned(),
                expected_k: self.n_outcomes,
            });
        }
        Ok(vec_p.iter().map(|&v| v / sum).collect())
    }

    fn clip_simplex(norm_p: &[f64]) -> Vec<f64> {
        let mut clipped: Vec<f64> = norm_p
            .iter()
            .map(|&v| v.clamp(PROB_EPS, 1.0 - PROB_EPS))
            .collect();
        let s: f64 = clipped.iter().sum();
        for v in &mut clipped {
            *v /= s;
        }
        clipped
    }

    fn compute_cat_consensus(
        &mut self,
        market_id: String,
        raw_forecasts: BTreeMap<usize, Vec<f64>>,
    ) -> CategoricalConsensus {
        let k = self.n_outcomes;
        let sorted_indices: Vec<usize> = raw_forecasts.keys().copied().collect();
        let (raw_weights, effective_n) = self.core.active_weights_and_neff(&sorted_indices);
        let weight_sum: f64 = raw_weights.iter().sum();

        let mut log_pool = vec![0.0_f64; k];
        let mut norm_weights_map = BTreeMap::new();
        let mut active_entries = Vec::with_capacity(sorted_indices.len());

        for (pos, &idx) in sorted_indices.iter().enumerate() {
            let w = raw_weights[pos];
            let w_norm = w / weight_sum;
            let raw_vec = raw_forecasts[&idx].clone();
            let clip_vec = Self::clip_simplex(&raw_vec);
            for c in 0..k {
                log_pool[c] += w_norm * clip_vec[c].ln();
            }
            norm_weights_map.insert(self.core.judge_ids[idx].clone(), w_norm);
            active_entries.push((idx, raw_vec, clip_vec, w));
        }

        let mean_log: f64 = log_pool.iter().sum::<f64>() / (k as f64);
        let mut logits = vec![0.0_f64; k];
        let mut max_logit = f64::NEG_INFINITY;
        for c in 0..k {
            let z = self.core.extremization * (log_pool[c] - mean_log);
            logits[c] = z;
            if z > max_logit {
                max_logit = z;
            }
        }
        let lse = max_logit
            + logits
                .iter()
                .map(|&z| (z - max_logit).exp())
                .sum::<f64>()
                .ln();
        let probs: Vec<f64> = logits.iter().map(|&z| (z - lse).exp()).collect();

        // Multi-class LMSR cost C(q) = b * ln(sum_c exp(q_c / b)) with centered q_c = b * logits[c]
        let lmsr_cost = self.core.liquidity_b * lse;
        let entropy: f64 = probs
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|&p| -p * p.ln())
            .sum();

        self.open_cat.insert(
            market_id.clone(),
            OpenCatMarket {
                probs: probs.clone(),
                raw_forecasts,
                active_entries,
            },
        );

        CategoricalConsensus {
            market_id,
            probs,
            effective_n,
            weights: norm_weights_map,
            entropy,
            lmsr_cost,
        }
    }

    /// Aggregate active judge `K`-class probability distributions into a de-cloned simplex consensus.
    pub fn quote(
        &mut self,
        market_id: impl Into<String>,
        predictions: &BTreeMap<String, Vec<f64>>,
    ) -> Result<CategoricalConsensus, BrierbookError> {
        let market_id = market_id.into();
        if market_id.trim().is_empty() {
            return Err(BrierbookError::EmptyMarketId);
        }
        if self.core.settled_markets.contains(&market_id) {
            return Err(BrierbookError::MarketAlreadySettled(market_id));
        }
        if predictions.is_empty() {
            return Err(BrierbookError::EmptyPredictions(market_id));
        }

        let mut raw_forecasts = BTreeMap::new();
        for (jid, vec_p) in predictions {
            let Some(&idx) = self.core.judge_index.get(jid.as_str()) else {
                return Err(BrierbookError::UnknownJudge(jid.clone()));
            };
            let norm_p = self.validate_simplex(jid, vec_p)?;
            raw_forecasts.insert(idx, norm_p);
        }
        Ok(self.compute_cat_consensus(market_id, raw_forecasts))
    }

    /// Submit or update a single judge's `K`-class forecast asynchronously.
    pub fn submit_forecast(
        &mut self,
        market_id: impl Into<String>,
        judge_id: &str,
        probs: &[f64],
    ) -> Result<CategoricalConsensus, BrierbookError> {
        let market_id = market_id.into();
        if market_id.trim().is_empty() {
            return Err(BrierbookError::EmptyMarketId);
        }
        if self.core.settled_markets.contains(&market_id) {
            return Err(BrierbookError::MarketAlreadySettled(market_id));
        }
        let Some(&idx) = self.core.judge_index.get(judge_id) else {
            return Err(BrierbookError::UnknownJudge(judge_id.to_owned()));
        };
        let norm_p = self.validate_simplex(judge_id, probs)?;
        let mut raw_forecasts = self
            .open_cat
            .remove(&market_id)
            .map(|om| om.raw_forecasts)
            .unwrap_or_default();
        raw_forecasts.insert(idx, norm_p);
        Ok(self.compute_cat_consensus(market_id, raw_forecasts))
    }

    /// Settle an open categorical market against `outcome in 0..n_outcomes`.
    pub fn settle(
        &mut self,
        market_id: &str,
        outcome: usize,
    ) -> Result<CategoricalSettlement, BrierbookError> {
        if market_id.trim().is_empty() {
            return Err(BrierbookError::EmptyMarketId);
        }
        if outcome >= self.n_outcomes {
            return Err(BrierbookError::InvalidCategoricalOutcome {
                outcome,
                n_outcomes: self.n_outcomes,
            });
        }
        if self.core.settled_markets.contains(market_id) {
            return Err(BrierbookError::MarketAlreadySettled(market_id.to_owned()));
        }
        let Some(open) = self.open_cat.remove(market_id) else {
            return Err(BrierbookError::UnknownMarket(market_id.to_owned()));
        };

        let k = self.n_outcomes;
        let weight_sum: f64 = open.active_entries.iter().map(|e| e.3).sum();
        let mut raw_scores = Vec::with_capacity(open.active_entries.len());
        let mut s_bar = 0.0_f64;

        for (idx, raw_p, clip_p, w) in &open.active_entries {
            let mut sq_sum = 0.0_f64;
            for (c, &pc) in raw_p.iter().enumerate() {
                let target = if c == outcome { 1.0 } else { 0.0 };
                sq_sum += (pc - target).powi(2);
            }
            let brier_loss = 0.5 * sq_sum;
            let score = match self.core.scoring_rule {
                ScoringRule::Brier => -brier_loss,
                ScoringRule::Log => clip_p[outcome].ln(),
            };
            self.core.settled_counts[*idx] += 1;
            self.core.cum_scores[*idx] += score;
            self.core.cum_brier_losses[*idx] += brier_loss;
            for (c, &p_c) in raw_p.iter().enumerate() {
                let target = if c == outcome { 1.0 } else { 0.0 };
                self.core.record_calibration(*idx, p_c, target);
            }
            s_bar += (*w / weight_sum) * score;
            raw_scores.push(score);
        }

        let mut scores_map = BTreeMap::new();
        for ((idx, _, _, _), &s_i) in open.active_entries.iter().zip(raw_scores.iter()) {
            let updated = (self.core.bankrolls[*idx]
                * (self.core.kelly_fraction * (s_i - s_bar)).exp())
            .max(self.core.bankroll_floor);
            self.core.bankrolls[*idx] = updated;
            scores_map.insert(self.core.judge_ids[*idx].clone(), s_i);
        }

        let m = self.core.judge_ids.len();
        let ff = self.core.forgetting_factor;
        if self.pair_residual_means.len() != m * m {
            // A legacy binary or serde restore may carry no means;
            // rebuild them rather than index past the end.
            self.pair_residual_means = vec![(vec![0.0; k], vec![0.0; k]); m * m];
        }
        // A hand-crafted serde restore can also carry the right
        // outer length with inner vectors that are not exactly
        // n_outcomes long; update_vectors indexes them by class,
        // so any such entry is rebuilt before use.
        for entry in self.pair_residual_means.iter_mut() {
            if entry.0.len() != k || entry.1.len() != k {
                *entry = (vec![0.0; k], vec![0.0; k]);
            }
        }
        for (a, &(i, ref rpi, _, _)) in open.active_entries.iter().enumerate() {
            for &(j, ref rpj, _, _) in &open.active_entries[(a + 1)..] {
                let (lo, hi, p_lo, p_hi) = if i < j {
                    (i, j, rpi, rpj)
                } else {
                    (j, i, rpj, rpi)
                };
                let mut r_lo = Vec::with_capacity(k);
                let mut r_hi = Vec::with_capacity(k);
                for c in 0..k {
                    let t = if c == outcome { 1.0 } else { 0.0 };
                    r_lo.push(p_lo[c] - t);
                    r_hi.push(p_hi[c] - t);
                }
                let (mean_lo, mean_hi) = &mut self.pair_residual_means[lo * m + hi];
                self.core.pair_moments[lo * m + hi]
                    .update_vectors(&r_lo, &r_hi, mean_lo, mean_hi, ff);
            }
        }

        let mid_owned = market_id.to_owned();
        if self.core.settled_markets.len() >= self.core.max_settled_history {
            if let Some(oldest) = self.core.settled_fifo.pop_front() {
                self.core.settled_markets.remove(&oldest);
            }
        }
        self.core.settled_markets.insert(mid_owned.clone());
        self.core.settled_fifo.push_back(mid_owned.clone());

        let mut bankrolls_map = BTreeMap::new();
        for (idx, id) in self.core.judge_ids.iter().enumerate() {
            bankrolls_map.insert(id.clone(), self.core.bankrolls[idx]);
        }

        let mut m_sq = 0.0_f64;
        for (c, &pc) in open.probs.iter().enumerate() {
            let t = if c == outcome { 1.0 } else { 0.0 };
            m_sq += (pc - t).powi(2);
        }
        let market_brier_loss = 0.5 * m_sq;
        let market_log_loss = -open.probs[outcome].clamp(PROB_EPS, 1.0 - PROB_EPS).ln();

        Ok(CategoricalSettlement {
            market_id: mid_owned,
            outcome,
            probs: open.probs,
            scores: scores_map,
            bankrolls: bankrolls_map,
            market_brier_loss,
            market_log_loss,
        })
    }

    #[must_use]
    /// Return current [`JudgeStats`] for every registered judge.
    pub fn judge_stats(&self) -> BTreeMap<String, JudgeStats> {
        self.core.judge_stats()
    }

    /// Return the [`CalibrationReport`] for one registered judge,
    /// computed over per-class (probability, indicator) pairs.
    pub fn calibration_report(&self, judge_id: &str) -> Result<CalibrationReport, BrierbookError> {
        self.core.calibration_report(judge_id)
    }

    /// Shrunk residual correlation between two registered judges, computed over per-class residual vectors. 1 for a judge with itself.
    pub fn residual_correlation(
        &self,
        judge_a: &str,
        judge_b: &str,
    ) -> Result<f64, BrierbookError> {
        self.core.residual_correlation(judge_a, judge_b)
    }

    #[must_use]
    /// Serialize the full market state to bytes. The snapshot starts with the header `BC03`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(SNAP_CAT_BRIERBOOK);
        buf.extend_from_slice(&(self.n_outcomes as u64).to_le_bytes());
        let core_b = self.core.to_bytes();
        buf.extend_from_slice(&(core_b.len() as u64).to_le_bytes());
        buf.extend_from_slice(&core_b);

        let mut keys: Vec<&String> = self.open_cat.keys().collect();
        keys.sort();
        buf.extend_from_slice(&(keys.len() as u64).to_le_bytes());
        for mid in keys {
            let om = &self.open_cat[mid];
            buf.extend_from_slice(&(mid.len() as u64).to_le_bytes());
            buf.extend_from_slice(mid.as_bytes());
            for &p in &om.probs {
                buf.extend_from_slice(&p.to_le_bytes());
            }
            buf.extend_from_slice(&(om.raw_forecasts.len() as u64).to_le_bytes());
            for (&j_idx, vec_p) in &om.raw_forecasts {
                buf.extend_from_slice(&(j_idx as u64).to_le_bytes());
                for &p in vec_p {
                    buf.extend_from_slice(&p.to_le_bytes());
                }
            }
            buf.extend_from_slice(&(om.active_entries.len() as u64).to_le_bytes());
            for (j_idx, raw_p, clip_p, w) in &om.active_entries {
                buf.extend_from_slice(&(*j_idx as u64).to_le_bytes());
                for &p in raw_p {
                    buf.extend_from_slice(&p.to_le_bytes());
                }
                for &p in clip_p {
                    buf.extend_from_slice(&p.to_le_bytes());
                }
                buf.extend_from_slice(&w.to_le_bytes());
            }
        }
        // Trailing pair-means section (0.4.0): per pair slot, the
        // lo and hi residual-vector means (n_outcomes f64 each).
        // Legacy snapshots end after the open markets and restore
        // with zeroed means.
        for (mean_lo, mean_hi) in &self.pair_residual_means {
            for &v in mean_lo {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in mean_hi {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        buf
    }

    /// Restore a [`CategoricalMarket`] from bytes produced by [`CategoricalMarket::to_bytes`].
    /// Snapshots without the trailing pair-means section that 0.4.0 added are also accepted.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BrierbookError> {
        if bytes.len() < 20 || &bytes[..4] != SNAP_CAT_BRIERBOOK {
            return Err(BrierbookError::InvalidSnapshot("bad categorical magic"));
        }
        let mut pos = 4_usize;
        let rd_u64 = |b: &[u8], p: &mut usize| -> Result<u64, BrierbookError> {
            if *p + 8 > b.len() {
                return Err(BrierbookError::InvalidSnapshot("unexpected EOF"));
            }
            let mut a = [0_u8; 8];
            a.copy_from_slice(&b[*p..*p + 8]);
            *p += 8;
            Ok(u64::from_le_bytes(a))
        };
        let rd_f64 = |b: &[u8], p: &mut usize| -> Result<f64, BrierbookError> {
            let v = f64::from_bits(rd_u64(b, p)?);
            if !v.is_finite() {
                return Err(BrierbookError::InvalidSnapshot("non-finite float"));
            }
            Ok(v)
        };

        let n_outcomes = usize::try_from(rd_u64(bytes, &mut pos)?)
            .map_err(|_| BrierbookError::InvalidSnapshot("overflow"))?;
        if !(2..=10_000).contains(&n_outcomes) {
            return Err(BrierbookError::InvalidOutcomeCount(n_outcomes));
        }
        let core_len = usize::try_from(rd_u64(bytes, &mut pos)?)
            .map_err(|_| BrierbookError::InvalidSnapshot("overflow"))?;
        if pos + core_len > bytes.len() {
            return Err(BrierbookError::InvalidSnapshot("core slice EOF"));
        }
        let core = Market::from_bytes(&bytes[pos..pos + core_len])?;
        pos += core_len;

        let n_open = usize::try_from(rd_u64(bytes, &mut pos)?)
            .map_err(|_| BrierbookError::InvalidSnapshot("overflow"))?;
        if n_open > bytes.len() - pos {
            return Err(BrierbookError::InvalidSnapshot(
                "open-market count exceeds remaining bytes",
            ));
        }
        let mut open_cat = HashMap::with_capacity(n_open);
        for _ in 0..n_open {
            let mlen = usize::try_from(rd_u64(bytes, &mut pos)?)
                .map_err(|_| BrierbookError::InvalidSnapshot("overflow"))?;
            if pos + mlen > bytes.len() {
                return Err(BrierbookError::InvalidSnapshot("mid EOF"));
            }
            let mid = std::str::from_utf8(&bytes[pos..pos + mlen])
                .map_err(|_| BrierbookError::InvalidSnapshot("invalid UTF-8"))?
                .to_owned();
            pos += mlen;
            if n_outcomes.saturating_mul(8) > bytes.len().saturating_sub(pos) {
                return Err(BrierbookError::InvalidSnapshot(
                    "outcome vector exceeds remaining bytes",
                ));
            }
            let mut probs = Vec::with_capacity(n_outcomes);
            for _ in 0..n_outcomes {
                probs.push(rd_f64(bytes, &mut pos)?);
            }
            let nf = usize::try_from(rd_u64(bytes, &mut pos)?)
                .map_err(|_| BrierbookError::InvalidSnapshot("overflow"))?;
            if nf > bytes.len() - pos {
                return Err(BrierbookError::InvalidSnapshot(
                    "forecast count exceeds remaining bytes",
                ));
            }
            let mut raw_forecasts = BTreeMap::new();
            for _ in 0..nf {
                let j_idx = usize::try_from(rd_u64(bytes, &mut pos)?)
                    .map_err(|_| BrierbookError::InvalidSnapshot("overflow"))?;
                if j_idx >= core.judge_ids.len() {
                    return Err(BrierbookError::InvalidSnapshot("judge index out of range"));
                }
                if n_outcomes.saturating_mul(8) > bytes.len().saturating_sub(pos) {
                    return Err(BrierbookError::InvalidSnapshot(
                        "outcome vector exceeds remaining bytes",
                    ));
                }
                let mut vp = Vec::with_capacity(n_outcomes);
                for _ in 0..n_outcomes {
                    vp.push(rd_f64(bytes, &mut pos)?);
                }
                raw_forecasts.insert(j_idx, vp);
            }
            let na = usize::try_from(rd_u64(bytes, &mut pos)?)
                .map_err(|_| BrierbookError::InvalidSnapshot("overflow"))?;
            if na > bytes.len() - pos {
                return Err(BrierbookError::InvalidSnapshot(
                    "active-entry count exceeds remaining bytes",
                ));
            }
            let mut active_entries = Vec::with_capacity(na);
            for _ in 0..na {
                let j_idx = usize::try_from(rd_u64(bytes, &mut pos)?)
                    .map_err(|_| BrierbookError::InvalidSnapshot("overflow"))?;
                if j_idx >= core.judge_ids.len() {
                    return Err(BrierbookError::InvalidSnapshot("judge index out of range"));
                }
                if n_outcomes.saturating_mul(16) > bytes.len().saturating_sub(pos) {
                    return Err(BrierbookError::InvalidSnapshot(
                        "outcome vector exceeds remaining bytes",
                    ));
                }
                let mut raw_p = Vec::with_capacity(n_outcomes);
                for _ in 0..n_outcomes {
                    raw_p.push(rd_f64(bytes, &mut pos)?);
                }
                let mut clip_p = Vec::with_capacity(n_outcomes);
                for _ in 0..n_outcomes {
                    clip_p.push(rd_f64(bytes, &mut pos)?);
                }
                let w = rd_f64(bytes, &mut pos)?;
                active_entries.push((j_idx, raw_p, clip_p, w));
            }
            open_cat.insert(
                mid,
                OpenCatMarket {
                    probs,
                    raw_forecasts,
                    active_entries,
                },
            );
        }
        // Trailing pair-means section (0.4.0), present only in
        // snapshots written by this version or later. The byte
        // budget is checked before anything is allocated: the
        // section's size scales with n_outcomes, which the wire
        // only range-checks, so allocating first would let a
        // crafted count amplify a small snapshot into a huge
        // allocation. Legacy snapshots leave the field empty; the
        // settle path rebuilds it on first use.
        let m = core.judge_ids.len();
        let mut pair_residual_means: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
        if pos < bytes.len() {
            if (m as u128 * m as u128 * n_outcomes as u128) * 16 > (bytes.len() - pos) as u128 {
                return Err(BrierbookError::InvalidSnapshot(
                    "pair-means section exceeds remaining bytes",
                ));
            }
            pair_residual_means = vec![(vec![0.0; n_outcomes], vec![0.0; n_outcomes]); m * m];
            for (mean_lo, mean_hi) in pair_residual_means.iter_mut() {
                for v in mean_lo.iter_mut() {
                    *v = rd_f64(bytes, &mut pos)?;
                    if !(-1.0..=1.0).contains(v) {
                        return Err(BrierbookError::InvalidSnapshot(
                            "residual mean out of range",
                        ));
                    }
                }
                for v in mean_hi.iter_mut() {
                    *v = rd_f64(bytes, &mut pos)?;
                    if !(-1.0..=1.0).contains(v) {
                        return Err(BrierbookError::InvalidSnapshot(
                            "residual mean out of range",
                        ));
                    }
                }
            }
        }
        if pos != bytes.len() {
            return Err(BrierbookError::InvalidSnapshot("trailing bytes"));
        }
        Ok(Self {
            n_outcomes,
            core,
            open_cat,
            pair_residual_means,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sybil_clones_discounted_in_effective_n_and_cholesky_consensus() {
        let mut judges = vec!["calibrated".to_owned()];
        for c in 0..6 {
            judges.push(format!("clone_{c}"));
        }

        let mut market = Market::with_options(
            judges.clone(),
            100.0,
            50.0,
            0.0,
            1.0,
            2.0,
            1.0,
            ScoringRule::Brier,
            0.98,
            1.15,
            true,
            500,
        )
        .unwrap();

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
        assert!(consensus.effective_n < 2.2);
        assert!(consensus.p_market < 0.60);

        let rt = Market::from_bytes(&market.to_bytes()).unwrap();
        assert_eq!(market, rt);
    }

    #[test]
    fn small_council_rbts_and_streaming_submit_forecast() {
        let judges = vec!["j1".into(), "j2".into(), "j3".into()];
        let mut m =
            Market::new(judges, 100.0, 50.0, 0.25, 1.0, 5.0, 1.0, ScoringRule::Brier).unwrap();
        let c1 = m.submit_forecast("async_1", "j1", 0.20).unwrap();
        assert!((c1.p_market - 0.20).abs() < 1e-5);
        let c2 = m.submit_forecast("async_1", "j2", 0.80).unwrap();
        assert!((c2.p_market - 0.50).abs() < 1e-5);
        m.settle("async_1", 1).unwrap();

        // 4 judges: 2 say 0, 2 say 1 ("surprisingly common" relative to 0.85 prior on 0!)
        let rbts = score_rbts(
            &[0, 0, 1, 1],
            &[
                vec![0.90, 0.10],
                vec![0.90, 0.10],
                vec![0.75, 0.25],
                vec![0.75, 0.25],
            ],
        )
        .unwrap();
        assert_eq!(rbts.winning_option, 1);
    }

    #[test]
    fn readme_v030_snippet() {
        let judges = vec!["cal".to_owned(), "clone_1".to_owned(), "clone_2".to_owned()];
        let mut cm = CategoricalMarket::new(
            judges,
            3,
            100.0,
            50.0,
            0.25,
            1.0,
            10.0,
            1.0,
            ScoringRule::Brier,
        )
        .unwrap();
        let preds = BTreeMap::from([
            ("cal".to_owned(), vec![0.8, 0.1, 0.1]),
            ("clone_1".to_owned(), vec![0.1, 0.8, 0.1]),
            ("clone_2".to_owned(), vec![0.1, 0.8, 0.1]),
        ]);
        let q = cm.quote("triage_42", &preds).unwrap();
        assert!((q.probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let _report = cm.settle("triage_42", 0).unwrap();
    }
}
