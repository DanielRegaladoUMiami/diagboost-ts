"""
Series profiling module for comprehensive time series diagnostics.

Provides comprehensive statistical and stationarity analysis of time series.
Combines multiple diagnostic tests and decomposition methods to create
a detailed profile of series characteristics.

Classes:
    SeriesProfile: Dataclass containing all diagnostic information

Functions:
    profile_series: Generate complete profile for a time series
"""

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss


@dataclass
class SeriesProfile:
    """Comprehensive diagnostic profile of a time series.

    Contains statistical summaries, stationarity tests, decomposition results,
    and interpretability metadata.

    Attributes:
        n: Number of observations in the series
        freq: Frequency specification (e.g., 'D', 'M', 'Y')
        seasonal_period: Period of seasonal component
        mean: Mean value of the series
        std: Standard deviation of the series
        skewness: Skewness of the distribution
        kurtosis: Excess kurtosis of the distribution
        min_val: Minimum value in the series
        max_val: Maximum value in the series
        range_val: Range (max - min)
        pct_missing: Percentage of missing values (0.0-1.0)
        pct_zeros: Percentage of exact zeros (0.0-1.0)
        n_outliers_iqr: Number of outliers detected via IQR method
        adf_statistic: Augmented Dickey-Fuller test statistic
        adf_pvalue: ADF test p-value
        kpss_statistic: KPSS test statistic
        kpss_pvalue: KPSS test p-value
        is_stationary: Boolean indicating combined stationarity interpretation
        stationarity_interpretation: Descriptive interpretation of stationarity
        trend_strength: Trend strength from STL (0-1)
        seasonal_strength: Seasonal strength from STL (0-1)
        decomposition: Dictionary with 'trend', 'seasonal', 'residual' arrays
    """
    # Series dimensions and frequency
    n: int
    freq: str
    seasonal_period: int

    # Descriptive statistics
    mean: float
    std: float
    skewness: float
    kurtosis: float
    min_val: float
    max_val: float
    range_val: float

    # Data quality
    pct_missing: float
    pct_zeros: float
    n_outliers_iqr: int

    # Stationarity tests
    adf_statistic: float
    adf_pvalue: float
    kpss_statistic: float
    kpss_pvalue: float
    is_stationary: bool
    stationarity_interpretation: str

    # Decomposition
    trend_strength: float
    seasonal_strength: float
    decomposition: Dict[str, np.ndarray] = field(default_factory=dict)

    def __repr__(self) -> str:
        """String representation of profile.

        Returns:
            Formatted summary string
        """
        return (
            f"SeriesProfile(n={self.n}, freq='{self.freq}', "
            f"mean={self.mean:.4f}, std={self.std:.4f}, "
            f"stationary={self.is_stationary})"
        )

    def summary_dict(self) -> Dict:
        """Convert profile to dictionary (excluding large arrays).

        Returns:
            Dictionary with all scalar and string attributes
        """
        return {
            'n': self.n,
            'freq': self.freq,
            'seasonal_period': self.seasonal_period,
            'mean': self.mean,
            'std': self.std,
            'skewness': self.skewness,
            'kurtosis': self.kurtosis,
            'min_val': self.min_val,
            'max_val': self.max_val,
            'range_val': self.range_val,
            'pct_missing': self.pct_missing,
            'pct_zeros': self.pct_zeros,
            'n_outliers_iqr': self.n_outliers_iqr,
            'adf_statistic': self.adf_statistic,
            'adf_pvalue': self.adf_pvalue,
            'kpss_statistic': self.kpss_statistic,
            'kpss_pvalue': self.kpss_pvalue,
            'is_stationary': self.is_stationary,
            'stationarity_interpretation': self.stationarity_interpretation,
            'trend_strength': self.trend_strength,
            'seasonal_strength': self.seasonal_strength,
        }


def _compute_descriptive_stats(y: np.ndarray) -> Dict[str, float]:
    """Compute basic descriptive statistics.

    Args:
        y: Input series (NaN values should be removed)

    Returns:
        Dictionary with mean, std, skewness, kurtosis, min, max, range
    """
    y_clean = y[~np.isnan(y)]

    return {
        'mean': float(np.mean(y_clean)),
        'std': float(np.std(y_clean, ddof=1)),
        'skewness': float(stats.skew(y_clean)),
        'kurtosis': float(stats.kurtosis(y_clean)),
        'min_val': float(np.min(y_clean)),
        'max_val': float(np.max(y_clean)),
        'range_val': float(np.max(y_clean) - np.min(y_clean)),
    }


def _compute_data_quality(y: np.ndarray) -> Dict[str, float]:
    """Compute data quality metrics.

    Args:
        y: Input series

    Returns:
        Dictionary with pct_missing, pct_zeros, n_outliers_iqr
    """
    n_total = len(y)
    n_missing = np.sum(np.isnan(y))
    pct_missing = n_missing / n_total if n_total > 0 else 0.0

    y_clean = y[~np.isnan(y)]
    n_zeros = np.sum(y_clean == 0)
    pct_zeros = n_zeros / len(y_clean) if len(y_clean) > 0 else 0.0

    # IQR-based outlier detection
    q1 = np.percentile(y_clean, 25)
    q3 = np.percentile(y_clean, 75)
    iqr = q3 - q1

    if iqr > 0:
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        n_outliers = np.sum((y_clean < lower_bound) | (y_clean > upper_bound))
    else:
        n_outliers = 0

    return {
        'pct_missing': float(pct_missing),
        'pct_zeros': float(pct_zeros),
        'n_outliers_iqr': int(n_outliers),
    }


def _adf_test(y: np.ndarray) -> Dict[str, float]:
    """Perform Augmented Dickey-Fuller test.

    Args:
        y: Input series (should have NaN removed)

    Returns:
        Dictionary with adf_statistic, adf_pvalue
    """
    try:
        adf_result = adfuller(y, autolag='AIC', regression='c')
        return {
            'adf_statistic': float(adf_result[0]),
            'adf_pvalue': float(adf_result[1]),
        }
    except Exception as e:
        # Return neutral values if test fails
        return {
            'adf_statistic': np.nan,
            'adf_pvalue': np.nan,
        }


def _kpss_test(y: np.ndarray) -> Dict[str, float]:
    """Perform KPSS test.

    Args:
        y: Input series (should have NaN removed)

    Returns:
        Dictionary with kpss_statistic, kpss_pvalue
    """
    try:
        kpss_result = kpss(y, regression='c', nlags='auto')
        return {
            'kpss_statistic': float(kpss_result[0]),
            'kpss_pvalue': float(kpss_result[1]),
        }
    except Exception as e:
        # Return neutral values if test fails
        return {
            'kpss_statistic': np.nan,
            'kpss_pvalue': np.nan,
        }


def _interpret_stationarity(adf_pvalue: float, kpss_pvalue: float) -> tuple:
    """Interpret combined ADF and KPSS results.

    ADF H0: Unit root (non-stationary)
    KPSS H0: Stationary

    Args:
        adf_pvalue: P-value from ADF test
        kpss_pvalue: P-value from KPSS test

    Returns:
        Tuple of (is_stationary, interpretation_string)
    """
    adf_rejects = adf_pvalue < 0.05  # Reject H0 of unit root -> stationary
    kpss_fails_reject = kpss_pvalue >= 0.05  # Fail to reject H0 of stationarity

    if np.isnan(adf_pvalue) or np.isnan(kpss_pvalue):
        return False, "Unable to determine (test failed)"

    if adf_rejects and kpss_fails_reject:
        return True, "Stationary (both ADF and KPSS agree)"
    elif adf_rejects and not kpss_fails_reject:
        return True, "Likely stationary (ADF says stationary, KPSS marginal)"
    elif not adf_rejects and kpss_fails_reject:
        return False, "Non-stationary (ADF suggests unit root)"
    else:
        return False, "Non-stationary (both tests suggest non-stationary)"


def _stl_decomposition(y: np.ndarray, seasonal_period: int) -> tuple:
    """Perform STL decomposition.

    Args:
        y: Input series (must not have NaN)
        seasonal_period: Period of seasonality

    Returns:
        Tuple of (trend, seasonal, residual arrays)
    """
    try:
        if seasonal_period < 2 or seasonal_period > len(y) // 2:
            # Invalid seasonal period, return zero components
            trend = np.zeros_like(y)
            seasonal = np.zeros_like(y)
            residual = y.copy()
        else:
            # STL requires: period= for the seasonal cycle length
            # seasonal= is the smoother window (must be odd, >= 7)
            seasonal_smoother = seasonal_period + (1 if seasonal_period % 2 == 0 else 0)
            seasonal_smoother = max(seasonal_smoother, 7)

            series = pd.Series(y)
            stl = STL(series, period=seasonal_period, seasonal=seasonal_smoother)
            result = stl.fit()
            trend = np.asarray(result.trend)
            seasonal = np.asarray(result.seasonal)
            residual = np.asarray(result.resid)

        return trend, seasonal, residual

    except Exception as e:
        # Return zero components if decomposition fails
        return np.zeros_like(y), np.zeros_like(y), y.copy()


def _compute_stl_strengths(trend: np.ndarray, seasonal: np.ndarray,
                            residual: np.ndarray) -> Dict[str, float]:
    """Compute trend and seasonal strength from decomposition.

    Trend strength: 1 - Var(resid) / Var(trend + resid)
    Seasonal strength: 1 - Var(resid) / Var(seasonal + resid)

    Args:
        trend: Trend component
        seasonal: Seasonal component
        residual: Residual component

    Returns:
        Dictionary with trend_strength, seasonal_strength
    """
    var_resid = np.var(residual)

    if var_resid == 0:
        trend_strength = 0.0
        seasonal_strength = 0.0
    else:
        var_trend_resid = np.var(trend + residual)
        var_seasonal_resid = np.var(seasonal + residual)

        trend_strength = max(0.0, 1.0 - var_resid / var_trend_resid) if var_trend_resid > 0 else 0.0
        seasonal_strength = max(0.0, 1.0 - var_resid / var_seasonal_resid) if var_seasonal_resid > 0 else 0.0

    return {
        'trend_strength': float(trend_strength),
        'seasonal_strength': float(seasonal_strength),
    }


def profile_series(y: pd.Series, freq: str = 'D', seasonal_period: int = 7) -> SeriesProfile:
    """Generate comprehensive profile of a time series.

    Performs all diagnostic tests and creates detailed profile including:
    - Descriptive statistics
    - Data quality metrics
    - Stationarity tests (ADF, KPSS)
    - STL decomposition and strength metrics
    - Outlier detection

    Args:
        y: Input time series (pandas Series)
        freq: Frequency specification (e.g., 'D' for daily, 'M' for monthly)
        seasonal_period: Period of seasonal component (e.g., 7 for daily with weekly seasonality)

    Returns:
        SeriesProfile object with all diagnostics

    Raises:
        ValueError: If series is too short or contains only NaN
    """
    # Validate input
    if not isinstance(y, pd.Series):
        y = pd.Series(y)

    y_values = y.values.astype(np.float64)
    n_total = len(y_values)

    if n_total < 3:
        raise ValueError(f"Series too short ({n_total}). Need at least 3 observations.")

    y_clean = y_values[~np.isnan(y_values)]

    if len(y_clean) == 0:
        raise ValueError("Series contains only NaN values")

    # Compute all metrics
    desc_stats = _compute_descriptive_stats(y_values)
    data_quality = _compute_data_quality(y_values)

    # Stationarity tests
    adf_results = _adf_test(y_clean)
    kpss_results = _kpss_test(y_clean)

    is_stationary, stationarity_interp = _interpret_stationarity(
        adf_results['adf_pvalue'],
        kpss_results['kpss_pvalue']
    )

    # Decomposition
    trend, seasonal, residual = _stl_decomposition(y_clean, seasonal_period)
    stl_strengths = _compute_stl_strengths(trend, seasonal, residual)

    # Create profile
    profile = SeriesProfile(
        n=n_total,
        freq=freq,
        seasonal_period=seasonal_period,
        mean=desc_stats['mean'],
        std=desc_stats['std'],
        skewness=desc_stats['skewness'],
        kurtosis=desc_stats['kurtosis'],
        min_val=desc_stats['min_val'],
        max_val=desc_stats['max_val'],
        range_val=desc_stats['range_val'],
        pct_missing=data_quality['pct_missing'],
        pct_zeros=data_quality['pct_zeros'],
        n_outliers_iqr=data_quality['n_outliers_iqr'],
        adf_statistic=adf_results['adf_statistic'],
        adf_pvalue=adf_results['adf_pvalue'],
        kpss_statistic=kpss_results['kpss_statistic'],
        kpss_pvalue=kpss_results['kpss_pvalue'],
        is_stationary=is_stationary,
        stationarity_interpretation=stationarity_interp,
        trend_strength=stl_strengths['trend_strength'],
        seasonal_strength=stl_strengths['seasonal_strength'],
        decomposition={
            'trend': trend,
            'seasonal': seasonal,
            'residual': residual,
        }
    )

    return profile
