"""
DiagBoostTS — Iterative Diagnostic Boosting for Time Series Forecasting
=======================================================================

The algorithm that builds the optimal forecasting model for your series,
piece by piece, guided by statistical diagnostics.

Quick Start:
    >>> from diagboost_ts import DiagBoostTS
    >>> engine = DiagBoostTS(y, freq='M')
    >>> result = engine.fit(horizon=12)
    >>> print(result.report)
    >>> result.plot_forecast()

With exogenous variables:
    >>> engine = DiagBoostTS(y, X_exog=exog_df, freq='M')
    >>> result = engine.fit(horizon=12, X_future=future_exog)

Configuration presets:
    >>> engine = DiagBoostTS(y, config='quick')   # Fast exploration
    >>> engine = DiagBoostTS(y, config='full')    # Maximum accuracy

Author: Daniel Regalado
Version: 1.0.0
"""

__version__ = '1.0.0'
__author__ = 'Daniel Regalado'

from diagboost_ts.core.engine import DiagBoostTS, DiagBoostResult
from diagboost_ts.core.config import DiagBoostConfig

__all__ = [
    'DiagBoostTS',
    'DiagBoostResult',
    'DiagBoostConfig',
    '__version__',
]
