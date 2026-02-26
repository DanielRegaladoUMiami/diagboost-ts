"""
Fractional differencing module for time series preprocessing.

Implements fractional differencing to achieve stationarity while
preserving temporal structure better than integer differencing.

Key features:
    - Automatic minimum fractional difference detection via ADF test
    - Efficient weight computation with configurable threshold
    - Inverse transformation to original scale
    - Handles edge cases (short series, constant series)

Classes:
    FractionalDifferencer: Manager for applying fractional differencing

Functions:
    find_minimum_fractional_d: Determine minimum d for stationarity
"""

from typing import Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


def fractional_diff_weights(d: float, size: int, threshold: float = 1e-5) -> np.ndarray:
    """Compute fractional differencing weights.

    Uses the binomial expansion to compute weights for fractional differencing:
    (1 - B)^d = sum_{k=0}^inf w_k * B^k

    where B is the backshift operator and w_k are the weights.

    The formula for weights is:
    w_0 = 1
    w_k = -w_{k-1} * (d - k + 1) / k

    Args:
        d: Differencing order (0 <= d <= 2 typically)
        size: Number of weights to compute
        threshold: Minimum absolute weight to include. Weights below this
                  are truncated to reduce computational cost.

    Returns:
        Array of weights with length <= size
    """
    weights = np.zeros(size)
    weights[0] = 1.0

    for k in range(1, size):
        weights[k] = -weights[k - 1] * (d - k + 1) / k

        # Truncate if weight is below threshold
        if np.abs(weights[k]) < threshold:
            weights = weights[:k]
            break

    return weights


def fractional_difference(y: np.ndarray, d: float, threshold: float = 1e-5) -> np.ndarray:
    """Apply fractional differencing to a series.

    Args:
        y: Input time series array
        d: Differencing order (0 <= d <= 2)
        threshold: Minimum absolute weight to include

    Returns:
        Fractionally differenced series (length = len(y) - len(weights) + 1)
    """
    y = np.asarray(y, dtype=np.float64)
    weights = fractional_diff_weights(d, len(y), threshold)

    n_diff = len(y) - len(weights) + 1
    diff_y = np.zeros(n_diff)

    for i in range(n_diff):
        diff_y[i] = np.dot(weights, y[i:i + len(weights)])

    return diff_y


def inverse_fractional_difference(y_diff: np.ndarray, y_prefix: np.ndarray,
                                   d: float, threshold: float = 1e-5) -> np.ndarray:
    """Inverse of fractional differencing to recover original scale.

    Args:
        y_diff: Fractionally differenced series
        y_prefix: Original series prefix (length = len(weights) - 1)
        d: Differencing order
        threshold: Minimum absolute weight to include

    Returns:
        Reconstructed series at original scale
    """
    y_diff = np.asarray(y_diff, dtype=np.float64)
    y_prefix = np.asarray(y_prefix, dtype=np.float64)

    # Reconstruct original series from differenced values
    weights = fractional_diff_weights(d, len(y_diff) + len(y_prefix), threshold)
    y_reconstructed = np.zeros(len(y_diff) + len(y_prefix))
    y_reconstructed[:len(y_prefix)] = y_prefix

    # Solve for y values given weights and differenced values
    for i in range(len(y_diff)):
        # y_diff[i] = weights @ y[i:i+len(weights)]
        # Solve for y[i + len(weights) - 1]
        idx = i + len(weights) - 1

        if idx < len(y_reconstructed):
            numerator = y_diff[i] - np.dot(weights[:-1], y_reconstructed[i:idx])
            y_reconstructed[idx] = numerator / weights[-1]

    return y_reconstructed


def find_minimum_fractional_d(y: np.ndarray,
                               adf_threshold: float = 0.05,
                               d_range: Tuple[float, float] = (0.0, 1.0),
                               step: float = 0.05,
                               weight_threshold: float = 1e-5) -> float:
    """Find minimum fractional difference order for stationarity.

    Tests values of d from the lower bound upward, returning the minimum d
    where the augmented Dickey-Fuller (ADF) test rejects the null hypothesis
    of a unit root at the specified significance level.

    Uses regression='ct' (constant + trend) to correctly handle series with
    deterministic trends, which would otherwise fool the ADF test.

    Args:
        y: Input time series array
        adf_threshold: Significance level for ADF test (default: 0.05)
        d_range: Tuple of (min_d, max_d) to test
        step: Step size for testing d values
        weight_threshold: Threshold for computing weights

    Returns:
        Minimum d value where series is stationary, or max_d if not found

    Raises:
        ValueError: If series is too short or contains invalid values
    """
    y = np.asarray(y, dtype=np.float64)

    if len(y) < 12:
        raise ValueError(f"Series too short ({len(y)}). Need at least 12 observations.")

    if np.any(np.isnan(y)) or np.any(np.isinf(y)):
        raise ValueError("Series contains NaN or inf values")

    if np.allclose(y, y[0]):
        # Constant series - already stationary in a sense
        return 0.0

    d_min, d_max = d_range
    d_values = np.arange(d_min, d_max + step, step)

    for d in d_values:
        try:
            if d == 0.0:
                # Test original series
                y_test = y
            else:
                y_test = fractional_difference(y, d, weight_threshold)

            if len(y_test) < 3:
                continue

            # Run ADF test with constant + trend regression ('ct')
            # This correctly handles series with deterministic trends
            # that would otherwise fool the test with regression='c'
            adf_result = adfuller(y_test, autolag='AIC', regression='ct')
            adf_pvalue = adf_result[1]

            # If p-value < threshold, reject null hypothesis (unit root)
            if adf_pvalue < adf_threshold:
                return float(d)

        except Exception as e:
            warnings.warn(f"ADF test failed for d={d}: {e}")
            continue

    # No stationary d found in range
    warnings.warn(f"No stationary d found in range {d_range}. Returning d_max={d_max}")
    return float(d_max)


class FractionalDifferencer:
    """Manager for fractional differencing transformation.

    Handles fitting, transforming, and inverse transforming with
    fractional differencing. Stores necessary information for reconstruction.

    Attributes:
        d: Differencing order
        threshold: Weight threshold for computation
        y_prefix: Original series prefix needed for inverse transformation
    """

    def __init__(self, d: float, threshold: float = 1e-5):
        """Initialize fractional differencer.

        Args:
            d: Differencing order (0 <= d <= 2)
            threshold: Minimum absolute weight to include in computation
        """
        if not 0 <= d <= 2:
            raise ValueError(f"d must be in [0, 2], got {d}")

        self.d = float(d)
        self.threshold = float(threshold)
        self.y_prefix: Optional[np.ndarray] = None
        self._weights: Optional[np.ndarray] = None

    def fit(self, y: np.ndarray) -> 'FractionalDifferencer':
        """Fit differencer to series.

        Stores the prefix of the original series needed for inverse transformation.

        Args:
            y: Input time series array

        Returns:
            Self for method chaining
        """
        y = np.asarray(y, dtype=np.float64)

        if self.d == 0.0:
            self.y_prefix = np.array([])
        else:
            # Compute weights to determine prefix length
            self._weights = fractional_diff_weights(self.d, len(y), self.threshold)
            # Prefix is the first (len(weights) - 1) elements
            prefix_len = len(self._weights) - 1
            self.y_prefix = y[:prefix_len].copy()

        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        """Apply fractional differencing.

        Args:
            y: Input time series array

        Returns:
            Fractionally differenced series
        """
        if self.d == 0.0:
            return y.copy()

        return fractional_difference(y, self.d, self.threshold)

    def inverse_transform(self, y_diff: np.ndarray) -> np.ndarray:
        """Inverse fractional differencing to recover original scale.

        Args:
            y_diff: Fractionally differenced series

        Returns:
            Reconstructed series at original scale

        Raises:
            ValueError: If differencer was not fit first
        """
        if self.y_prefix is None:
            raise ValueError("Differencer must be fit before inverse_transform")

        if self.d == 0.0:
            return y_diff.copy()

        return inverse_fractional_difference(y_diff, self.y_prefix, self.d, self.threshold)

    def fit_transform(self, y: np.ndarray) -> np.ndarray:
        """Fit and transform in one step.

        Args:
            y: Input time series array

        Returns:
            Fractionally differenced series
        """
        self.fit(y)
        return self.transform(y)

    @property
    def d_value(self) -> float:
        """Get differencing order.

        Returns:
            Current d parameter
        """
        return self.d

    @property
    def n_weights(self) -> int:
        """Get number of weights used.

        Returns:
            Length of weight vector, or 0 if d=0
        """
        if self._weights is None:
            if self.d == 0.0:
                return 1
            # Recompute to determine length
            self._weights = fractional_diff_weights(self.d, 10000, self.threshold)

        return len(self._weights)

    def __repr__(self) -> str:
        """String representation.

        Returns:
            Descriptive string
        """
        return f"FractionalDifferencer(d={self.d}, n_weights={self.n_weights})"
