"""brierbook: Correlation-discounted LMSR market and Bayesian Truth Serum aggregator."""

from ._brierbook import (
    BtsResult,
    CalibrationBinReport,
    CalibrationReport,
    CategoricalConsensus,
    CategoricalMarket,
    CategoricalSettlement,
    Consensus,
    JudgeStats,
    Market,
    SettlementReport,
    score_bts,
    score_rbts,
)

__version__ = "0.4.0"

__all__ = [
    "BtsResult",
    "CalibrationBinReport",
    "CalibrationReport",
    "CategoricalConsensus",
    "CategoricalMarket",
    "CategoricalSettlement",
    "Consensus",
    "JudgeStats",
    "Market",
    "SettlementReport",
    "score_bts",
    "score_rbts",
]
