"""Residual-driven feature discovery for time series forecasting.

This module implements residual-based feature discovery, a unique capability
of DiagBoostTS that identifies exogenous variables and their lags that help
explain model residuals, revealing where the model is underperforming.
"""

import warnings
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sklearn.feature_selection import mutual_info_regression


@dataclass
class ResidualFeatureDiscoveryResult:
    """Container for residual-based feature discovery results.

    Attributes:
        features: List of discovered features (dicts with variable, lag, correlation, mi_score)
        summary_df: DataFrame summary of discovered features
        corr_threshold: Correlation threshold used
        mi_threshold: MI threshold used
        max_lag: Maximum lag searched
    """
    features: List[Dict[str, Any]]
    summary_df: pd.DataFrame
    corr_threshold: float
    mi_threshold: float
    max_lag: int


def discover_residual_features(residuals: np.ndarray,
                               X_exog: pd.DataFrame,
                               max_lag: int = 4,
                               corr_threshold: float = 0.15,
                               mi_threshold: float = 0.1) -> List[Dict[str, Any]]:
    """Discover exogenous variables and lags that explain residuals.

    For each exogenous variable and each lag up to max_lag, computes:
    1. Correlation between lagged exogenous variable and residuals
    2. Mutual information between lagged exogenous variable and residuals

    Includes a feature if:
        |correlation| > corr_threshold OR MI > mi_threshold

    This identifies where the model fails to capture information already
    present in exogenous variables, suggesting valuable new features.

    Args:
        residuals: 1D array of model residuals
        X_exog: DataFrame of exogenous variables
        max_lag: Maximum lag to test (default: 4)
        corr_threshold: Minimum absolute correlation for inclusion (default: 0.15)
        mi_threshold: Minimum MI score for inclusion (default: 0.1)

    Returns:
        List of discovered features, each with:
            {
                'variable': str (column name),
                'lag': int,
                'correlation': float (Pearson correlation),
                'mi_score': float (mutual information),
                'strength': str ('high', 'medium', 'low')
            }
        Sorted by absolute correlation (descending).

    Raises:
        ValueError: If inputs have incompatible lengths or invalid parameters
        TypeError: If inputs are not correct types
    """
    if isinstance(residuals, pd.Series):
        residuals_arr = residuals.values
    elif isinstance(residuals, np.ndarray):
        residuals_arr = residuals
    else:
        raise TypeError(f"residuals must be Series or array, got {type(residuals)}")

    if not isinstance(X_exog, pd.DataFrame):
        raise TypeError(f"X_exog must be DataFrame, got {type(X_exog)}")

    if len(residuals_arr) != len(X_exog):
        raise ValueError(
            f"residuals and X_exog must have same length, "
            f"got {len(residuals_arr)} and {len(X_exog)}"
        )

    if not isinstance(max_lag, int) or max_lag < 1:
        raise ValueError(f"max_lag must be positive integer, got {max_lag}")

    if not (0 <= corr_threshold <= 1):
        raise ValueError(f"corr_threshold must be in [0, 1], got {corr_threshold}")

    if not (0 <= mi_threshold):
        raise ValueError(f"mi_threshold must be non-negative, got {mi_threshold}")

    n = len(residuals_arr)
    max_lag = min(max_lag, n - 1)

    discovered_features = []

    for col in X_exog.columns:
        col_vals = X_exog[col].values

        for lag in range(1, max_lag + 1):
            # Create lagged feature
            lagged = np.roll(col_vals, lag)
            # First 'lag' rows wrap around; exclude them
            valid_idx = slice(lag, None)
            lagged_valid = lagged[valid_idx]
            residuals_valid = residuals_arr[valid_idx]

            if len(lagged_valid) < 2:
                continue

            # Compute correlation
            correlation = np.corrcoef(lagged_valid, residuals_valid)[0, 1]
            if np.isnan(correlation):
                correlation = 0.0

            # Compute mutual information
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    X_reshape = lagged_valid.reshape(-1, 1)
                    mi_score = float(
                        mutual_info_regression(
                            X_reshape, residuals_valid, random_state=42
                        )[0]
                    )
            except Exception:
                mi_score = 0.0

            # Determine if feature is discovered
            if abs(correlation) > corr_threshold or mi_score > mi_threshold:
                # Classify strength based on correlation magnitude
                abs_corr = abs(correlation)
                if abs_corr > 0.5:
                    strength = 'high'
                elif abs_corr > 0.3:
                    strength = 'medium'
                else:
                    strength = 'low'

                discovered_features.append({
                    'variable': col,
                    'lag': lag,
                    'correlation': float(correlation),
                    'mi_score': float(mi_score),
                    'strength': strength
                })

    # Sort by absolute correlation (descending)
    discovered_features.sort(
        key=lambda x: abs(x['correlation']),
        reverse=True
    )

    return discovered_features


class ResidualFeatureDiscovery:
    """Discoverer of exogenous features via residual analysis.

    This class maintains state across multiple discovery passes and provides
    convenient methods for discovering valuable features that the current
    model is not capturing.

    Attributes:
        corr_threshold: Minimum correlation magnitude for discovery
        mi_threshold: Minimum MI score for discovery
        max_lag: Maximum lag to search
        discovered_features_: List of discovered features (populated after discover())
    """

    def __init__(self, corr_threshold: float = 0.15,
                 mi_threshold: float = 0.1,
                 max_lag: int = 4):
        """Initialize ResidualFeatureDiscovery.

        Args:
            corr_threshold: Minimum absolute correlation (default: 0.15)
            mi_threshold: Minimum MI score (default: 0.1)
            max_lag: Maximum lag to search (default: 4)

        Raises:
            ValueError: If thresholds or max_lag are invalid
        """
        if not (0 <= corr_threshold <= 1):
            raise ValueError(f"corr_threshold must be in [0, 1], got {corr_threshold}")
        if not (0 <= mi_threshold):
            raise ValueError(f"mi_threshold must be non-negative, got {mi_threshold}")
        if not isinstance(max_lag, int) or max_lag < 1:
            raise ValueError(f"max_lag must be positive integer, got {max_lag}")

        self.corr_threshold = corr_threshold
        self.mi_threshold = mi_threshold
        self.max_lag = max_lag
        self.discovered_features_: List[Dict[str, Any]] = []

    def discover(self, residuals: np.ndarray,
                 X_exog: pd.DataFrame) -> List[Dict[str, Any]]:
        """Discover exogenous features explaining residuals.

        Args:
            residuals: Model residuals (1D array or Series)
            X_exog: DataFrame of exogenous variables

        Returns:
            List of discovered features, sorted by correlation strength

        Raises:
            ValueError: If inputs have incompatible shapes or types
        """
        if len(residuals) != len(X_exog):
            raise ValueError(
                f"residuals and X_exog must have same length, "
                f"got {len(residuals)} and {len(X_exog)}"
            )

        self.discovered_features_ = discover_residual_features(
            residuals=residuals,
            X_exog=X_exog,
            max_lag=self.max_lag,
            corr_threshold=self.corr_threshold,
            mi_threshold=self.mi_threshold
        )

        return self.discovered_features_

    def get_summary(self) -> pd.DataFrame:
        """Get summary DataFrame of discovered features.

        Returns:
            DataFrame with columns:
                - variable: Exogenous variable name
                - lag: Lag index
                - correlation: Pearson correlation with residuals
                - mi_score: Mutual information score
                - strength: Classification (high/medium/low)

        Raises:
            RuntimeError: If discover() has not been called
        """
        if not self.discovered_features_:
            raise RuntimeError(
                "No features discovered yet. Call discover() first."
            )

        return pd.DataFrame(self.discovered_features_)

    def get_variable_lags(self) -> Dict[str, List[int]]:
        """Get mapping of variables to their discovered lags.

        Returns:
            Dictionary mapping variable name to list of discovered lags
            (e.g., {'temp': [1, 2], 'humidity': [1, 3, 4]})

        Raises:
            RuntimeError: If discover() has not been called
        """
        if not self.discovered_features_:
            raise RuntimeError(
                "No features discovered yet. Call discover() first."
            )

        var_lags = {}
        for feat in self.discovered_features_:
            var = feat['variable']
            lag = feat['lag']
            if var not in var_lags:
                var_lags[var] = []
            var_lags[var].append(lag)

        # Sort lags for each variable
        for var in var_lags:
            var_lags[var].sort()

        return var_lags

    def get_high_strength_features(self) -> List[Dict[str, Any]]:
        """Get only high-strength discovered features.

        Returns:
            List of features with strength == 'high', sorted by correlation

        Raises:
            RuntimeError: If discover() has not been called
        """
        if not self.discovered_features_:
            raise RuntimeError(
                "No features discovered yet. Call discover() first."
            )

        return [f for f in self.discovered_features_ if f['strength'] == 'high']

    def get_features_for_variable(self, variable: str) -> List[Dict[str, Any]]:
        """Get all discovered features for a specific variable.

        Args:
            variable: Name of exogenous variable

        Returns:
            List of discovered features for that variable, sorted by correlation

        Raises:
            RuntimeError: If discover() has not been called
        """
        if not self.discovered_features_:
            raise RuntimeError(
                "No features discovered yet. Call discover() first."
            )

        return [f for f in self.discovered_features_ if f['variable'] == variable]

    def reset(self) -> None:
        """Clear discovered features."""
        self.discovered_features_ = []

    def __repr__(self) -> str:
        """String representation of ResidualFeatureDiscovery."""
        n_discovered = len(self.discovered_features_)
        return (
            f"ResidualFeatureDiscovery("
            f"corr_threshold={self.corr_threshold}, "
            f"mi_threshold={self.mi_threshold}, "
            f"max_lag={self.max_lag}, "
            f"n_discovered={n_discovered})"
        )

    def __str__(self) -> str:
        """User-friendly string representation."""
        if not self.discovered_features_:
            return f"{self.__class__.__name__} (no features discovered)"

        summary = self.get_summary()
        return (
            f"{self.__class__.__name__}\n"
            f"  Discovered {len(self.discovered_features_)} features\n"
            f"  Variables: {', '.join(set(f['variable'] for f in self.discovered_features_))}\n"
            f"  Max correlation: {max(abs(f['correlation']) for f in self.discovered_features_):.3f}\n"
            f"  Max MI: {max(f['mi_score'] for f in self.discovered_features_):.3f}"
        )
