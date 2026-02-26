"""Fourier term generation for seasonal modeling.

This module provides Fourier feature generation for capturing seasonal patterns
in time series data. Fourier terms are useful for modeling multiple seasonal
patterns with fewer features than traditional dummy/one-hot encoding.
"""

import numpy as np
import pandas as pd
from typing import Optional, List


def generate_fourier_terms(n: int, period: int, K: int,
                           start_index: int = 0) -> pd.DataFrame:
    """Generate Fourier sin/cos pairs for seasonal modeling.

    For a period m and K harmonics, generates:
        sin_k(t) = sin(2π * k * t / m)
        cos_k(t) = cos(2π * k * t / m)

    This approach allows flexible seasonal modeling with fewer features than
    categorical encoding while maintaining interpretability.

    Args:
        n: Number of observations to generate
        period: Seasonal period (e.g., 12 for monthly, 52 for weekly, 365 for daily)
        K: Number of Fourier harmonics (automatically capped at period//2)
        start_index: Starting time index (default: 0, useful for future periods)

    Returns:
        pd.DataFrame: DataFrame with columns 'fourier_sin_1', 'fourier_cos_1',
                     'fourier_sin_2', 'fourier_cos_2', ..., 'fourier_sin_K', 'fourier_cos_K'

    Raises:
        ValueError: If n, period, or K are non-positive
        ValueError: If period < 2

    Examples:
        >>> fourier_df = generate_fourier_terms(n=24, period=12, K=3)
        >>> fourier_df.shape
        (24, 6)
        >>> fourier_df.columns.tolist()
        ['fourier_sin_1', 'fourier_cos_1', 'fourier_sin_2', 'fourier_cos_2', ...]
    """
    if not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n}")
    if not isinstance(period, int) or period < 2:
        raise ValueError(f"period must be an integer >= 2, got {period}")
    if not isinstance(K, int) or K <= 0:
        raise ValueError(f"K must be a positive integer, got {K}")

    # Cap K at period//2 to avoid redundancy
    K_capped = min(K, period // 2)
    if K > K_capped:
        K = K_capped

    # Generate time indices
    t = np.arange(start_index, start_index + n, dtype=np.float64)

    # Create Fourier terms
    terms = {}
    for k in range(1, K + 1):
        angle = 2 * np.pi * k * t / period
        terms[f'fourier_sin_{k}'] = np.sin(angle)
        terms[f'fourier_cos_{k}'] = np.cos(angle)

    return pd.DataFrame(terms)


def generate_future_fourier(n_historical: int, horizon: int,
                            period: int, K: int) -> pd.DataFrame:
    """Generate Fourier terms for future forecast periods.

    Ensures continuity with historical Fourier features by starting the
    time index at n_historical.

    Args:
        n_historical: Number of historical observations (used to set starting index)
        horizon: Number of future periods to generate
        period: Seasonal period (must match training data)
        K: Number of Fourier harmonics (must match training data)

    Returns:
        pd.DataFrame: Fourier features for future periods

    Raises:
        ValueError: If n_historical or horizon are non-positive

    Examples:
        >>> future_fourier = generate_future_fourier(100, 24, 12, 3)
        >>> future_fourier.shape
        (24, 6)
    """
    if not isinstance(n_historical, int) or n_historical <= 0:
        raise ValueError(f"n_historical must be positive, got {n_historical}")
    if not isinstance(horizon, int) or horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")

    return generate_fourier_terms(horizon, period, K, start_index=n_historical)


class FourierFeatures:
    """Fourier feature generator with memory for train/forecast consistency.

    This class maintains state about the number of training observations,
    ensuring that Fourier features generated for future periods are continuous
    with the training data features.

    Attributes:
        period (int): Seasonal period
        K (int): Number of Fourier harmonics
        n_fitted (int): Number of training observations fitted
    """

    def __init__(self, period: int, K: int):
        """Initialize FourierFeatures generator.

        Args:
            period: Seasonal period (e.g., 12 for monthly data)
            K: Number of Fourier harmonics to generate

        Raises:
            ValueError: If period < 2 or K <= 0
        """
        if not isinstance(period, int) or period < 2:
            raise ValueError(f"period must be an integer >= 2, got {period}")
        if not isinstance(K, int) or K <= 0:
            raise ValueError(f"K must be a positive integer, got {K}")

        self.period = period
        self.K = min(K, period // 2)
        self.n_fitted = 0

    def fit_transform(self, n: int) -> pd.DataFrame:
        """Generate Fourier terms for training data.

        Stores n for use in future period generation.

        Args:
            n: Number of training observations

        Returns:
            pd.DataFrame: Fourier features for training period

        Raises:
            ValueError: If n <= 0
        """
        if not isinstance(n, int) or n <= 0:
            raise ValueError(f"n must be a positive integer, got {n}")

        self.n_fitted = n
        return generate_fourier_terms(n, self.period, self.K)

    def transform_future(self, horizon: int) -> pd.DataFrame:
        """Generate Fourier terms for future forecast periods.

        Must call fit_transform() before using this method.

        Args:
            horizon: Number of future periods to generate

        Returns:
            pd.DataFrame: Fourier features for forecast period

        Raises:
            ValueError: If fit_transform() not called or horizon <= 0
            RuntimeError: If fit_transform() has not been called
        """
        if self.n_fitted == 0:
            raise RuntimeError(
                "Must call fit_transform() before transform_future(). "
                "Call fit_transform() with training data first."
            )
        if not isinstance(horizon, int) or horizon <= 0:
            raise ValueError(f"horizon must be a positive integer, got {horizon}")

        return generate_future_fourier(self.n_fitted, horizon, self.period, self.K)

    @property
    def feature_names(self) -> List[str]:
        """Get list of Fourier feature column names.

        Returns:
            List of feature names in order: sin_1, cos_1, sin_2, cos_2, ...

        Examples:
            >>> ff = FourierFeatures(12, 3)
            >>> ff.feature_names
            ['fourier_sin_1', 'fourier_cos_1', 'fourier_sin_2', ...]
        """
        names = []
        for k in range(1, self.K + 1):
            names.extend([f'fourier_sin_{k}', f'fourier_cos_{k}'])
        return names

    @property
    def n_features(self) -> int:
        """Get total number of Fourier features.

        Returns:
            int: 2 * K (each harmonic generates sin and cos term)
        """
        return 2 * self.K

    def __repr__(self) -> str:
        """String representation of FourierFeatures."""
        return (
            f"FourierFeatures(period={self.period}, K={self.K}, "
            f"n_fitted={self.n_fitted}, n_features={self.n_features})"
        )
