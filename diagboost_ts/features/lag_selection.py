"""Feature selection using PACF, Mutual Information, and Granger Causality.

This module provides advanced lag and exogenous variable selection methods
for time series forecasting, including partial autocorrelation function (PACF),
mutual information, and Granger causality tests.
"""

import warnings
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

import numpy as np
import pandas as pd

from statsmodels.tsa.stattools import pacf, grangercausalitytests
from sklearn.feature_selection import mutual_info_regression


@dataclass
class FeatureSelectionResult:
    """Container for feature selection results.

    Attributes:
        selected_lags: Dictionary of selected lags by method (pacf, mi, etc.)
        selected_exog: List of selected exogenous variables
        pacf_results: Dictionary with PACF analysis results
        mi_results: Dictionary with MI analysis results
        granger_results: Dictionary with Granger causality results
        summary_table: DataFrame summarizing all results
    """
    selected_lags: Dict[str, List[int]]
    selected_exog: List[str]
    pacf_results: Dict[str, Any]
    mi_results: Dict[str, Any]
    granger_results: Dict[str, Any]
    summary_table: pd.DataFrame


def select_lags_pacf(y: pd.Series, max_lag: int,
                     significance_level: float = 0.05) -> Dict[str, Any]:
    """Select lags using Partial Autocorrelation Function (PACF).

    Uses the PACF to identify significant lags, with significance determined
    by 95% confidence intervals around zero.

    Args:
        y: Target time series
        max_lag: Maximum lag to consider
        significance_level: Significance level for confidence intervals
                           (default: 0.05 for 95% CI)

    Returns:
        Dictionary containing:
            - 'lags': List of selected lag indices
            - 'pacf_values': Dict mapping lag -> PACF value
            - 'threshold': Confidence interval threshold
            - 'n': Number of observations

    Raises:
        ValueError: If max_lag < 1 or y has less than 2 observations
        TypeError: If y is not a pandas Series or numpy array
    """
    if isinstance(y, pd.Series):
        y_vals = y.values
    elif isinstance(y, np.ndarray):
        y_vals = y
    else:
        raise TypeError(f"y must be pandas Series or numpy array, got {type(y)}")

    if len(y_vals) < 2:
        raise ValueError(f"y must have at least 2 observations, got {len(y_vals)}")
    if not isinstance(max_lag, int) or max_lag < 1:
        raise ValueError(f"max_lag must be positive integer, got {max_lag}")

    n = len(y_vals)
    max_lag = min(max_lag, n - 1)

    # Calculate PACF with confidence intervals
    # nlags includes lag 0, so nlags=max_lag gives us max_lag terms
    pacf_values = pacf(y_vals, nlags=max_lag, method='ywm')
    pacf_ci = 1.96 / np.sqrt(n)  # 95% confidence interval threshold

    # Select lags where |PACF| exceeds threshold (excluding lag 0)
    selected_lags = [
        lag for lag in range(1, len(pacf_values))
        if abs(pacf_values[lag]) > pacf_ci
    ]

    pacf_dict = {lag: float(pacf_values[lag]) for lag in range(len(pacf_values))}

    return {
        'lags': selected_lags,
        'pacf_values': pacf_dict,
        'threshold': float(pacf_ci),
        'n': n
    }


def select_lags_mi(y: pd.Series, max_lag: int,
                   threshold_ratio: float = 0.5) -> Dict[str, Any]:
    """Select lags using Mutual Information (MI) scoring.

    Computes mutual information between lagged versions of y and y itself.
    Selects lags where MI exceeds a threshold ratio of maximum MI.

    Args:
        y: Target time series
        max_lag: Maximum lag to consider
        threshold_ratio: Fraction of max MI to use as threshold
                        (default: 0.5 means select lags with MI >= 0.5*max(MI))

    Returns:
        Dictionary containing:
            - 'lags': List of selected lag indices
            - 'mi_scores': Dict mapping lag -> MI score
            - 'threshold': MI threshold used for selection
            - 'n': Number of observations

    Raises:
        ValueError: If max_lag < 1 or threshold_ratio not in (0, 1]
        TypeError: If y is not a pandas Series or numpy array
    """
    if isinstance(y, pd.Series):
        y_vals = y.values
    elif isinstance(y, np.ndarray):
        y_vals = y
    else:
        raise TypeError(f"y must be pandas Series or numpy array, got {type(y)}")

    if len(y_vals) < 2:
        raise ValueError(f"y must have at least 2 observations, got {len(y_vals)}")
    if not isinstance(max_lag, int) or max_lag < 1:
        raise ValueError(f"max_lag must be positive integer, got {max_lag}")
    if not (0 < threshold_ratio <= 1):
        raise ValueError(f"threshold_ratio must be in (0, 1], got {threshold_ratio}")

    n = len(y_vals)
    max_lag = min(max_lag, n - 1)

    # Create lagged features
    X_lags = np.column_stack([
        np.roll(y_vals, lag)[max_lag:] for lag in range(1, max_lag + 1)
    ])
    y_target = y_vals[max_lag:]

    # Compute mutual information
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mi_scores = mutual_info_regression(X_lags, y_target, random_state=42)

    mi_dict = {lag: float(mi_scores[lag - 1]) for lag in range(1, max_lag + 1)}

    # Select lags exceeding threshold
    if len(mi_scores) > 0:
        threshold = threshold_ratio * np.max(mi_scores)
        selected_lags = [
            lag for lag in range(1, max_lag + 1)
            if mi_dict[lag] >= threshold
        ]
    else:
        threshold = 0.0
        selected_lags = []

    return {
        'lags': selected_lags,
        'mi_scores': mi_dict,
        'threshold': float(threshold),
        'n': n
    }


def select_exog_granger(y: pd.Series, X_exog: pd.DataFrame, max_lag: int = 4,
                        p_threshold: float = 0.05) -> Dict[str, Any]:
    """Test Granger causality of exogenous variables on target.

    For each exogenous variable, tests whether its lagged values improve
    prediction of y beyond y's own lags (Granger causality).

    Args:
        y: Target time series
        X_exog: DataFrame of exogenous variables
        max_lag: Maximum lag to test (default: 4)
        p_threshold: P-value threshold for significance (default: 0.05)

    Returns:
        Dictionary with structure:
            {
                'column_name': {
                    'lags': [list of significant lags],
                    'p_values': {lag: p_value, ...},
                    'significant': bool (True if any lag is significant)
                },
                'n': number of observations,
                'max_lag': max_lag tested
            }

    Raises:
        ValueError: If max_lag < 1 or insufficient observations
        TypeError: If inputs are not correct types
    """
    if isinstance(y, pd.Series):
        y_vals = y.values
    else:
        raise TypeError(f"y must be pandas Series, got {type(y)}")

    if not isinstance(X_exog, pd.DataFrame):
        raise TypeError(f"X_exog must be DataFrame, got {type(X_exog)}")

    if not isinstance(max_lag, int) or max_lag < 1:
        raise ValueError(f"max_lag must be positive integer, got {max_lag}")

    n = len(y_vals)
    if n < max_lag + 2:
        raise ValueError(
            f"Need at least {max_lag + 2} observations, got {n}"
        )

    results = {}

    for col in X_exog.columns:
        exog_vals = X_exog[col].values
        max_lag_actual = min(max_lag, n - 2)

        # Prepare data for Granger test
        # grangercausalitytests requires data as [y, X] pairs
        data = np.column_stack([y_vals, exog_vals])

        col_results = {'lags': [], 'p_values': {}, 'significant': False}

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gc_test = grangercausalitytests(
                    data, max_lag_actual, verbose=False
                )

            # Extract p-values from test results
            for lag in range(1, max_lag_actual + 1):
                # gc_test returns list of tuples (F-stat, p-value, lag, n_obs)
                p_value = gc_test[lag - 1][1][0]  # F-test p-value
                col_results['p_values'][lag] = float(p_value)

                if p_value < p_threshold:
                    col_results['lags'].append(lag)
                    col_results['significant'] = True

        except Exception as e:
            # If test fails, mark as non-significant
            warnings.warn(
                f"Granger test failed for column '{col}': {str(e)}",
                RuntimeWarning
            )
            col_results['lags'] = []
            col_results['significant'] = False

        results[col] = col_results

    results['n'] = n
    results['max_lag'] = max_lag_actual

    return results


def create_lag_features(y: pd.Series, lags: List[int]) -> pd.DataFrame:
    """Create lagged features from time series.

    Args:
        y: Target time series
        lags: List of lag indices to create

    Returns:
        DataFrame with columns named 'lag_1', 'lag_2', etc.
        (rows with NaN values from lagging are included)

    Raises:
        ValueError: If lags contains invalid indices
        TypeError: If y is not Series/array or lags not list
    """
    if isinstance(y, pd.Series):
        y_vals = y.values
        index = y.index
    elif isinstance(y, np.ndarray):
        y_vals = y
        index = None
    else:
        raise TypeError(f"y must be Series or array, got {type(y)}")

    if not isinstance(lags, (list, np.ndarray)):
        raise TypeError(f"lags must be list or array, got {type(lags)}")

    if len(lags) == 0:
        return pd.DataFrame(index=index)

    lag_features = {}
    for lag in lags:
        if not isinstance(lag, (int, np.integer)) or lag < 1:
            raise ValueError(f"All lags must be positive integers, got {lag}")

        lag_features[f'lag_{lag}'] = np.roll(y_vals, lag)
        # First 'lag' rows are wraparound; mark as NaN
        lag_features[f'lag_{lag}'][:lag] = np.nan

    return pd.DataFrame(lag_features, index=index)


def create_exog_lag_features(X_exog: pd.DataFrame,
                              lag_dict: Dict[str, List[int]]) -> pd.DataFrame:
    """Create lagged features from exogenous variables.

    Args:
        X_exog: DataFrame of exogenous variables
        lag_dict: Dictionary mapping column names to lists of lags
                 (e.g., {'temp': [1, 2, 3], 'humidity': [1, 2]})

    Returns:
        DataFrame with lagged exogenous features
        (e.g., 'temp_lag_1', 'temp_lag_2', 'humidity_lag_1', etc.)

    Raises:
        ValueError: If column in lag_dict not in X_exog
        TypeError: If inputs are not correct types
    """
    if not isinstance(X_exog, pd.DataFrame):
        raise TypeError(f"X_exog must be DataFrame, got {type(X_exog)}")
    if not isinstance(lag_dict, dict):
        raise TypeError(f"lag_dict must be dict, got {type(lag_dict)}")

    lag_features_list = []

    for col, lags in lag_dict.items():
        if col not in X_exog.columns:
            raise ValueError(f"Column '{col}' not found in X_exog")

        if not isinstance(lags, (list, np.ndarray)):
            raise TypeError(f"lags for column '{col}' must be list/array")

        col_vals = X_exog[col].values

        for lag in lags:
            if not isinstance(lag, (int, np.integer)) or lag < 1:
                raise ValueError(
                    f"All lags must be positive integers, got {lag}"
                )

            lagged = np.roll(col_vals, lag)
            lagged[:lag] = np.nan
            lag_features_list.append(
                pd.DataFrame({f'{col}_lag_{lag}': lagged}, index=X_exog.index)
            )

    if len(lag_features_list) == 0:
        return pd.DataFrame(index=X_exog.index)

    return pd.concat(lag_features_list, axis=1)


class FeatureSelector:
    """Unified feature selection using multiple methods.

    Combines PACF, MI, and Granger causality to select lags and exogenous
    variables for time series forecasting.

    Attributes:
        config: Configuration dictionary with selection parameters
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize FeatureSelector.

        Args:
            config: Configuration dictionary with keys:
                - 'max_lag': Maximum lag to consider (default: 12)
                - 'pacf_significance': PACF significance level (default: 0.05)
                - 'mi_threshold_ratio': MI threshold ratio (default: 0.5)
                - 'granger_max_lag': Granger max lag (default: 4)
                - 'granger_p_threshold': Granger p-value threshold (default: 0.05)
        """
        self.config = config or {}
        self.max_lag = self.config.get('max_lag', 12)
        self.pacf_significance = self.config.get('pacf_significance', 0.05)
        self.mi_threshold_ratio = self.config.get('mi_threshold_ratio', 0.5)
        self.granger_max_lag = self.config.get('granger_max_lag', 4)
        self.granger_p_threshold = self.config.get('granger_p_threshold', 0.05)

    def select_all(self, y: pd.Series,
                   X_exog: Optional[pd.DataFrame] = None) -> FeatureSelectionResult:
        """Perform comprehensive feature selection.

        Args:
            y: Target time series
            X_exog: Optional DataFrame of exogenous variables

        Returns:
            FeatureSelectionResult object with all selection results

        Raises:
            ValueError: If y has insufficient observations
        """
        if len(y) < self.max_lag + 2:
            raise ValueError(
                f"y has {len(y)} observations but need at least {self.max_lag + 2}"
            )

        # Select lags
        pacf_results = select_lags_pacf(
            y, self.max_lag, self.pacf_significance
        )
        mi_results = select_lags_mi(
            y, self.max_lag, self.mi_threshold_ratio
        )

        selected_lags = {
            'pacf': pacf_results['lags'],
            'mi': mi_results['lags'],
            'combined': list(set(pacf_results['lags']) | set(mi_results['lags']))
        }

        # Select exogenous variables
        selected_exog = []
        granger_results = {}

        if X_exog is not None and len(X_exog) > 0:
            granger_results = select_exog_granger(
                y, X_exog, self.granger_max_lag, self.granger_p_threshold
            )

            for col in X_exog.columns:
                if granger_results.get(col, {}).get('significant', False):
                    selected_exog.append(col)

        # Create summary table
        summary_data = []
        for lag in selected_lags['combined']:
            summary_data.append({
                'Feature': f'lag_{lag}',
                'Type': 'Target',
                'PACF': pacf_results['pacf_values'].get(lag),
                'MI': mi_results['mi_scores'].get(lag),
                'Granger_p': None,
                'Include': 'Yes'
            })

        for col in X_exog.columns if X_exog is not None else []:
            include = 'Yes' if col in selected_exog else 'No'
            g_result = granger_results.get(col, {})
            summary_data.append({
                'Feature': col,
                'Type': 'Exogenous',
                'PACF': None,
                'MI': None,
                'Granger_p': min(g_result.get('p_values', {}).values())
                             if g_result.get('p_values') else None,
                'Include': include
            })

        summary_table = pd.DataFrame(summary_data)

        return FeatureSelectionResult(
            selected_lags=selected_lags,
            selected_exog=selected_exog,
            pacf_results=pacf_results,
            mi_results=mi_results,
            granger_results=granger_results,
            summary_table=summary_table
        )
