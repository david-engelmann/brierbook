#![warn(missing_docs)]
//! Python bindings for `brierbook` correlation-discounted forecasting markets and Bayesian Truth Serum.

use std::collections::BTreeMap;
use std::str::FromStr;

use brierbook::{
    score_bts as core_score_bts, score_rbts as core_score_rbts, BrierbookError,
    BtsResult as CoreBtsResult, CalibrationBinReport as CoreCalBinReport,
    CalibrationReport as CoreCalReport, CategoricalConsensus as CoreCatConsensus,
    CategoricalMarket as CoreCatMarket, CategoricalSettlement as CoreCatSettlement,
    Consensus as CoreConsensus, JudgeStats as CoreJudgeStats, Market as CoreMarket, ScoringRule,
    SettlementReport as CoreSettlementReport,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn to_py_err(err: BrierbookError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// Correlation-discounted binary consensus quote returned by `Market.quote` or `submit_forecast`.
#[pyclass(name = "Consensus", module = "brierbook", frozen, from_py_object)]
#[derive(Debug, Clone)]
pub struct PyConsensus {
    inner: CoreConsensus,
}

#[pymethods]
impl PyConsensus {
    #[getter]
    fn market_id(&self) -> &str {
        &self.inner.market_id
    }

    #[getter]
    fn p_market(&self) -> f64 {
        self.inner.p_market
    }

    #[getter]
    fn effective_n(&self) -> f64 {
        self.inner.effective_n
    }

    #[getter]
    fn weights(&self) -> BTreeMap<String, f64> {
        self.inner.weights.clone()
    }

    #[getter]
    fn entropy(&self) -> f64 {
        self.inner.entropy
    }

    #[getter]
    fn lmsr_cost(&self) -> f64 {
        self.inner.lmsr_cost
    }

    fn __repr__(&self) -> String {
        format!(
            "Consensus(market_id={:?}, p_market={:.6}, effective_n={:.4}, entropy={:.6})",
            self.inner.market_id, self.inner.p_market, self.inner.effective_n, self.inner.entropy
        )
    }
}

#[pyclass(
    name = "SettlementReport",
    module = "brierbook",
    frozen,
    from_py_object
)]
/// Post-settlement scores, bankrolls, and market losses returned by `Market.settle`.
#[derive(Debug, Clone)]
pub struct PySettlementReport {
    inner: CoreSettlementReport,
}

#[pymethods]
impl PySettlementReport {
    #[getter]
    fn market_id(&self) -> &str {
        &self.inner.market_id
    }

    #[getter]
    fn outcome(&self) -> u8 {
        self.inner.outcome
    }

    #[getter]
    fn p_market(&self) -> f64 {
        self.inner.p_market
    }

    #[getter]
    fn scores(&self) -> BTreeMap<String, f64> {
        self.inner.scores.clone()
    }

    #[getter]
    fn bankrolls(&self) -> BTreeMap<String, f64> {
        self.inner.bankrolls.clone()
    }

    #[getter]
    fn market_brier_loss(&self) -> f64 {
        self.inner.market_brier_loss
    }

    #[getter]
    fn market_log_loss(&self) -> f64 {
        self.inner.market_log_loss
    }

    fn __repr__(&self) -> String {
        format!(
            "SettlementReport(market_id={:?}, outcome={}, p_market={:.6}, market_brier_loss={:.6})",
            self.inner.market_id,
            self.inner.outcome,
            self.inner.p_market,
            self.inner.market_brier_loss
        )
    }
}

/// Per-judge bankroll, settlement count, cumulative score, mean Brier loss, and effective weight.
#[pyclass(name = "JudgeStats", module = "brierbook", frozen, from_py_object)]
#[derive(Debug, Clone)]
pub struct PyJudgeStats {
    inner: CoreJudgeStats,
}

#[pymethods]
impl PyJudgeStats {
    #[getter]
    fn judge_id(&self) -> &str {
        &self.inner.judge_id
    }

    #[getter]
    fn bankroll(&self) -> f64 {
        self.inner.bankroll
    }

    #[getter]
    fn markets_settled(&self) -> usize {
        self.inner.markets_settled
    }

    #[getter]
    fn cumulative_score(&self) -> f64 {
        self.inner.cumulative_score
    }

    #[getter]
    fn mean_brier_loss(&self) -> f64 {
        self.inner.mean_brier_loss
    }

    #[getter]
    fn effective_weight(&self) -> f64 {
        self.inner.effective_weight
    }

    fn __repr__(&self) -> String {
        format!(
            "JudgeStats(judge_id={:?}, bankroll={:.4}, markets_settled={}, effective_weight={:.4})",
            self.inner.judge_id,
            self.inner.bankroll,
            self.inner.markets_settled,
            self.inner.effective_weight
        )
    }
}

/// Respondent and option scores returned by `score_bts` or `score_rbts`.
#[pyclass(name = "BtsResult", module = "brierbook", frozen, from_py_object)]
#[derive(Debug, Clone)]
pub struct PyBtsResult {
    inner: CoreBtsResult,
}

#[pymethods]
impl PyBtsResult {
    #[getter]
    fn judge_scores(&self) -> Vec<f64> {
        self.inner.judge_scores.clone()
    }

    #[getter]
    fn information_scores(&self) -> Vec<f64> {
        self.inner.information_scores.clone()
    }

    #[getter]
    fn prediction_scores(&self) -> Vec<f64> {
        self.inner.prediction_scores.clone()
    }

    #[getter]
    fn option_scores(&self) -> Vec<f64> {
        self.inner.option_scores.clone()
    }

    #[getter]
    fn winning_option(&self) -> usize {
        self.inner.winning_option
    }

    fn __repr__(&self) -> String {
        format!(
            "BtsResult(winning_option={}, option_scores={:?})",
            self.inner.winning_option, self.inner.option_scores
        )
    }
}

#[pyclass(
    name = "CalibrationBinReport",
    module = "brierbook",
    frozen,
    from_py_object
)]
/// One reliability bin in a `CalibrationReport`.
#[derive(Debug, Clone)]
pub struct PyCalibrationBinReport {
    inner: CoreCalBinReport,
}

#[pymethods]
impl PyCalibrationBinReport {
    #[getter]
    fn lower(&self) -> f64 {
        self.inner.lower
    }

    #[getter]
    fn upper(&self) -> f64 {
        self.inner.upper
    }

    #[getter]
    fn count(&self) -> f64 {
        self.inner.count
    }

    #[getter]
    fn mean_forecast(&self) -> Option<f64> {
        self.inner.mean_forecast
    }

    #[getter]
    fn observed_frequency(&self) -> Option<f64> {
        self.inner.observed_frequency
    }

    fn __repr__(&self) -> String {
        format!(
            "CalibrationBinReport(lower={:.2}, upper={:.2}, count={}, mean_forecast={:?}, observed_frequency={:?})",
            self.inner.lower,
            self.inner.upper,
            self.inner.count,
            self.inner.mean_forecast,
            self.inner.observed_frequency
        )
    }
}

#[pyclass(
    name = "CalibrationReport",
    module = "brierbook",
    frozen,
    from_py_object
)]
/// Ten-bin reliability report with observation count, `ece`, and `mce`.
#[derive(Debug, Clone)]
pub struct PyCalibrationReport {
    inner: CoreCalReport,
}

#[pymethods]
impl PyCalibrationReport {
    #[getter]
    fn judge_id(&self) -> &str {
        &self.inner.judge_id
    }

    #[getter]
    fn bins(&self) -> Vec<PyCalibrationBinReport> {
        self.inner
            .bins
            .iter()
            .cloned()
            .map(|inner| PyCalibrationBinReport { inner })
            .collect()
    }

    #[getter]
    fn observations(&self) -> f64 {
        self.inner.observations
    }

    #[getter]
    fn ece(&self) -> f64 {
        self.inner.ece
    }

    #[getter]
    fn mce(&self) -> f64 {
        self.inner.mce
    }

    fn __repr__(&self) -> String {
        format!(
            "CalibrationReport(judge_id={:?}, observations={}, ece={:.6}, mce={:.6})",
            self.inner.judge_id, self.inner.observations, self.inner.ece, self.inner.mce
        )
    }
}

/// Persistent multi-judge binary LMSR forecasting market with shrunk residual correlation discounting.
#[pyclass(name = "Market", module = "brierbook")]
pub struct PyMarket {
    inner: CoreMarket,
}

#[pymethods]
impl PyMarket {
    #[new]
    #[pyo3(signature = (judges, initial_bankroll=100.0, liquidity_b=50.0, kelly_fraction=0.25, corr_penalty=1.0, shrinkage_k=10.0, bankroll_floor=1.0, scoring_rule="brier", forgetting_factor=1.0, extremization=1.0, use_cholesky=false, max_settled_history=100000))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        judges: Vec<String>,
        initial_bankroll: f64,
        liquidity_b: f64,
        kelly_fraction: f64,
        corr_penalty: f64,
        shrinkage_k: f64,
        bankroll_floor: f64,
        scoring_rule: &str,
        forgetting_factor: f64,
        extremization: f64,
        use_cholesky: bool,
        max_settled_history: usize,
    ) -> PyResult<Self> {
        let parsed_rule = ScoringRule::from_str(scoring_rule).map_err(to_py_err)?;
        let inner = CoreMarket::with_options(
            judges,
            initial_bankroll,
            liquidity_b,
            kelly_fraction,
            corr_penalty,
            shrinkage_k,
            bankroll_floor,
            parsed_rule,
            forgetting_factor,
            extremization,
            use_cholesky,
            max_settled_history,
        )
        .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn quote(
        &mut self,
        market_id: String,
        predictions: BTreeMap<String, f64>,
    ) -> PyResult<PyConsensus> {
        let inner = self
            .inner
            .quote(market_id, &predictions)
            .map_err(to_py_err)?;
        Ok(PyConsensus { inner })
    }

    fn submit_forecast(
        &mut self,
        market_id: String,
        judge_id: &str,
        probability: f64,
    ) -> PyResult<PyConsensus> {
        let inner = self
            .inner
            .submit_forecast(market_id, judge_id, probability)
            .map_err(to_py_err)?;
        Ok(PyConsensus { inner })
    }

    fn settle(&mut self, market_id: &str, outcome: i64) -> PyResult<PySettlementReport> {
        let checked_outcome = match outcome {
            0 => 0_u8,
            1 => 1_u8,
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid outcome: {other} (must be 0 or 1)"
                )));
            }
        };
        let inner = self
            .inner
            .settle(market_id, checked_outcome)
            .map_err(to_py_err)?;
        Ok(PySettlementReport { inner })
    }

    fn judge_stats(&self) -> BTreeMap<String, PyJudgeStats> {
        self.inner
            .judge_stats()
            .into_iter()
            .map(|(k, inner)| (k, PyJudgeStats { inner }))
            .collect()
    }

    fn residual_correlation(&self, judge_a: &str, judge_b: &str) -> PyResult<f64> {
        self.inner
            .residual_correlation(judge_a, judge_b)
            .map_err(to_py_err)
    }

    fn calibration_report(&self, judge_id: &str) -> PyResult<PyCalibrationReport> {
        let inner = self.inner.calibration_report(judge_id).map_err(to_py_err)?;
        Ok(PyCalibrationReport { inner })
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let inner = CoreMarket::from_bytes(data).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!("Market(judges={})", self.inner.judge_stats().len())
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        let cls = py.get_type::<Self>();
        let from_bytes = cls.getattr("from_bytes")?.unbind();
        Ok((from_bytes, (self.to_bytes(py),)))
    }
}

#[pyclass(
    name = "CategoricalConsensus",
    module = "brierbook",
    frozen,
    from_py_object
)]
/// Multi-class simplex consensus quote returned by `CategoricalMarket.quote` or `submit_forecast`.
#[derive(Debug, Clone)]
pub struct PyCategoricalConsensus {
    inner: CoreCatConsensus,
}

#[pymethods]
impl PyCategoricalConsensus {
    #[getter]
    fn market_id(&self) -> &str {
        &self.inner.market_id
    }

    #[getter]
    fn probs(&self) -> Vec<f64> {
        self.inner.probs.clone()
    }

    #[getter]
    fn effective_n(&self) -> f64 {
        self.inner.effective_n
    }

    #[getter]
    fn weights(&self) -> BTreeMap<String, f64> {
        self.inner.weights.clone()
    }

    #[getter]
    fn entropy(&self) -> f64 {
        self.inner.entropy
    }

    #[getter]
    fn lmsr_cost(&self) -> f64 {
        self.inner.lmsr_cost
    }

    fn __repr__(&self) -> String {
        format!(
            "CategoricalConsensus(market_id={:?}, probs={:?}, effective_n={:.3})",
            self.inner.market_id, self.inner.probs, self.inner.effective_n
        )
    }
}

#[pyclass(
    name = "CategoricalSettlement",
    module = "brierbook",
    frozen,
    from_py_object
)]
/// Multi-class post-settlement scores, bankrolls, and losses returned by `CategoricalMarket.settle`.
#[derive(Debug, Clone)]
pub struct PyCategoricalSettlement {
    inner: CoreCatSettlement,
}

#[pymethods]
impl PyCategoricalSettlement {
    #[getter]
    fn market_id(&self) -> &str {
        &self.inner.market_id
    }

    #[getter]
    fn outcome(&self) -> usize {
        self.inner.outcome
    }

    #[getter]
    fn probs(&self) -> Vec<f64> {
        self.inner.probs.clone()
    }

    #[getter]
    fn scores(&self) -> BTreeMap<String, f64> {
        self.inner.scores.clone()
    }

    #[getter]
    fn bankrolls(&self) -> BTreeMap<String, f64> {
        self.inner.bankrolls.clone()
    }

    #[getter]
    fn market_brier_loss(&self) -> f64 {
        self.inner.market_brier_loss
    }

    #[getter]
    fn market_log_loss(&self) -> f64 {
        self.inner.market_log_loss
    }

    fn __repr__(&self) -> String {
        format!(
            "CategoricalSettlement(market_id={:?}, outcome={}, market_brier_loss={:.5})",
            self.inner.market_id, self.inner.outcome, self.inner.market_brier_loss
        )
    }
}

/// Persistent multi-judge `K`-outcome simplex forecasting market with centered residual correlation.
#[pyclass(name = "CategoricalMarket", module = "brierbook")]
pub struct PyCategoricalMarket {
    inner: CoreCatMarket,
}

#[pymethods]
impl PyCategoricalMarket {
    #[new]
    #[pyo3(signature = (judges, n_outcomes, initial_bankroll=100.0, liquidity_b=50.0, kelly_fraction=0.25, corr_penalty=1.0, shrinkage_k=10.0, bankroll_floor=1.0, scoring_rule="brier", forgetting_factor=1.0, extremization=1.0, use_cholesky=false, max_settled_history=100000))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        judges: Vec<String>,
        n_outcomes: usize,
        initial_bankroll: f64,
        liquidity_b: f64,
        kelly_fraction: f64,
        corr_penalty: f64,
        shrinkage_k: f64,
        bankroll_floor: f64,
        scoring_rule: &str,
        forgetting_factor: f64,
        extremization: f64,
        use_cholesky: bool,
        max_settled_history: usize,
    ) -> PyResult<Self> {
        let parsed_rule = ScoringRule::from_str(scoring_rule).map_err(to_py_err)?;
        let inner = CoreCatMarket::with_options(
            judges,
            n_outcomes,
            initial_bankroll,
            liquidity_b,
            kelly_fraction,
            corr_penalty,
            shrinkage_k,
            bankroll_floor,
            parsed_rule,
            forgetting_factor,
            extremization,
            use_cholesky,
            max_settled_history,
        )
        .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_outcomes(&self) -> usize {
        self.inner.n_outcomes()
    }

    fn quote(
        &mut self,
        market_id: String,
        predictions: BTreeMap<String, Vec<f64>>,
    ) -> PyResult<PyCategoricalConsensus> {
        let inner = self
            .inner
            .quote(market_id, &predictions)
            .map_err(to_py_err)?;
        Ok(PyCategoricalConsensus { inner })
    }

    fn submit_forecast(
        &mut self,
        market_id: String,
        judge_id: &str,
        probs: Vec<f64>,
    ) -> PyResult<PyCategoricalConsensus> {
        let inner = self
            .inner
            .submit_forecast(market_id, judge_id, &probs)
            .map_err(to_py_err)?;
        Ok(PyCategoricalConsensus { inner })
    }

    fn settle(&mut self, market_id: &str, outcome: isize) -> PyResult<PyCategoricalSettlement> {
        let Ok(u_out) = usize::try_from(outcome) else {
            return Err(PyValueError::new_err(format!(
                "invalid categorical outcome: {outcome} (must be >= 0)"
            )));
        };
        let inner = self.inner.settle(market_id, u_out).map_err(to_py_err)?;
        Ok(PyCategoricalSettlement { inner })
    }

    fn judge_stats(&self) -> BTreeMap<String, PyJudgeStats> {
        self.inner
            .judge_stats()
            .into_iter()
            .map(|(k, inner)| (k, PyJudgeStats { inner }))
            .collect()
    }

    fn residual_correlation(&self, judge_a: &str, judge_b: &str) -> PyResult<f64> {
        self.inner
            .residual_correlation(judge_a, judge_b)
            .map_err(to_py_err)
    }

    fn calibration_report(&self, judge_id: &str) -> PyResult<PyCalibrationReport> {
        let inner = self.inner.calibration_report(judge_id).map_err(to_py_err)?;
        Ok(PyCalibrationReport { inner })
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let inner = CoreCatMarket::from_bytes(data).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "CategoricalMarket(judges={}, outcomes={})",
            self.inner.judge_stats().len(),
            self.inner.n_outcomes(),
        )
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        let cls = py.get_type::<Self>();
        let from_bytes = cls.getattr("from_bytes")?.unbind();
        Ok((from_bytes, (self.to_bytes(py),)))
    }
}

fn check_bts_reports(reports: Vec<isize>) -> PyResult<Vec<usize>> {
    let mut checked = Vec::with_capacity(reports.len());
    for (idx, r) in reports.into_iter().enumerate() {
        let Ok(ur) = usize::try_from(r) else {
            return Err(PyValueError::new_err(format!(
                "negative BTS report at index {idx}: {r}"
            )));
        };
        checked.push(ur);
    }
    Ok(checked)
}

#[pyfunction]
fn score_bts(
    py: Python<'_>,
    reports: Vec<isize>,
    peer_predictions: Vec<Vec<f64>>,
) -> PyResult<PyBtsResult> {
    let checked = check_bts_reports(reports)?;
    let inner = py
        .detach(|| core_score_bts(&checked, &peer_predictions))
        .map_err(to_py_err)?;
    Ok(PyBtsResult { inner })
}

#[pyfunction]
fn score_rbts(
    py: Python<'_>,
    reports: Vec<isize>,
    peer_predictions: Vec<Vec<f64>>,
) -> PyResult<PyBtsResult> {
    let checked = check_bts_reports(reports)?;
    let inner = py
        .detach(|| core_score_rbts(&checked, &peer_predictions))
        .map_err(to_py_err)?;
    Ok(PyBtsResult { inner })
}

#[pymodule]
fn _brierbook(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyConsensus>()?;
    m.add_class::<PySettlementReport>()?;
    m.add_class::<PyCategoricalConsensus>()?;
    m.add_class::<PyCategoricalSettlement>()?;
    m.add_class::<PyCategoricalMarket>()?;
    m.add_class::<PyJudgeStats>()?;
    m.add_class::<PyCalibrationBinReport>()?;
    m.add_class::<PyCalibrationReport>()?;
    m.add_class::<PyBtsResult>()?;
    m.add_class::<PyMarket>()?;
    m.add_function(wrap_pyfunction!(score_bts, m)?)?;
    m.add_function(wrap_pyfunction!(score_rbts, m)?)?;
    Ok(())
}
