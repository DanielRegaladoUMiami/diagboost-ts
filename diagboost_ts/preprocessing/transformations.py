"""
Data transformation module for time series preprocessing.

Provides unified interface for various transformations including identity, log,
square root, Box-Cox, and Yeo-Johnson transformations. Includes automatic
transformation selection via cross-validation.

Classes:
    TransformResult: Dataclass holding transformation metadata and functions
    TransformationGrid: Manager for applying and selecting optimal transformations

Functions:
    identity_transform: No transformation (baseline)
    log_transform: Natural logarithm transformation
    sqrt_transform: Square root transformation
    boxcox_transform: Box-Cox power transformation
    yeojohnson_transform: Yeo-Johnson transformation (handles negative values)
"""

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import boxcox, yeojohnson


@dataclass
class TransformResult:
    """Result of a transformation application.

    Attributes:
        name: Descriptive name of the transformation
        transform_fn: Callable that applies the transformation
        inverse_fn: Callable that reverses the transformation
        params: Dict containing transformation parameters (e.g., lambda for Box-Cox)
        rmse: Optional RMSE score from cross-validation evaluation
    """
    name: str
    transform_fn: Callable
    inverse_fn: Callable
    params: dict = field(default_factory=dict)
    rmse: Optional[float] = None


def identity_transform(y: np.ndarray) -> np.ndarray:
    """Apply identity transformation (no change).

    Args:
        y: Input array

    Returns:
        Unchanged input array
    """
    return y.copy()


def _identity_inverse(y: np.ndarray) -> np.ndarray:
    """Inverse of identity transformation.

    Args:
        y: Input array

    Returns:
        Unchanged input array
    """
    return y.copy()


def log_transform(y: np.ndarray, epsilon: Optional[float] = None) -> Tuple[np.ndarray, float]:
    """Apply natural logarithm transformation with automatic epsilon detection.

    For non-negative data, adds a small epsilon to avoid log(0).
    Handles zeros and negative values by automatic epsilon detection.

    Args:
        y: Input array. Must be non-negative (after epsilon adjustment).
        epsilon: Shift parameter to add before log. If None, auto-detects from data.
                Auto-detection uses 1e-8 if all values are positive, or
                1e-8 + abs(y.min()) if negative values exist.

    Returns:
        Tuple of (transformed array, epsilon used)

    Raises:
        ValueError: If data contains NaN or inf values
    """
    y = np.asarray(y, dtype=np.float64)

    if np.any(np.isnan(y)) or np.any(np.isinf(y)):
        raise ValueError("Input contains NaN or inf values")

    if epsilon is None:
        if np.any(y <= 0):
            epsilon = 1e-8 + abs(y.min())
        else:
            epsilon = 1e-8

    return np.log(y + epsilon), epsilon


def _log_inverse(y: np.ndarray, epsilon: float) -> np.ndarray:
    """Inverse of log transformation.

    Args:
        y: Log-transformed array
        epsilon: Epsilon that was added before log transformation

    Returns:
        Original scale data
    """
    return np.exp(y) - epsilon


def sqrt_transform(y: np.ndarray) -> np.ndarray:
    """Apply square root transformation.

    Only applicable to non-negative data. Useful for data with
    decreasing variance proportional to the mean.

    Args:
        y: Non-negative input array

    Returns:
        Square root transformed array

    Raises:
        ValueError: If data contains negative values
    """
    y = np.asarray(y, dtype=np.float64)

    if np.any(y < 0):
        raise ValueError("sqrt_transform requires non-negative values")

    return np.sqrt(y)


def _sqrt_inverse(y: np.ndarray) -> np.ndarray:
    """Inverse of square root transformation.

    Args:
        y: Square root transformed array

    Returns:
        Original scale data
    """
    return y ** 2


def boxcox_transform(y: np.ndarray) -> Tuple[np.ndarray, float]:
    """Apply Box-Cox power transformation.

    Finds optimal lambda parameter to normalize data distribution.
    Requires strictly positive values.

    Args:
        y: Strictly positive input array

    Returns:
        Tuple of (transformed array, lambda parameter)

    Raises:
        ValueError: If data contains non-positive values
    """
    y = np.asarray(y, dtype=np.float64)

    if np.any(y <= 0):
        raise ValueError("boxcox_transform requires strictly positive values")

    transformed, lambda_param = boxcox(y)
    return transformed, lambda_param


def _boxcox_inverse(y: np.ndarray, lambda_param: float) -> np.ndarray:
    """Inverse of Box-Cox transformation.

    Args:
        y: Box-Cox transformed array
        lambda_param: Lambda parameter from forward transformation

    Returns:
        Original scale data
    """
    if np.isclose(lambda_param, 0.0):
        return np.exp(y)
    else:
        return (y * lambda_param + 1.0) ** (1.0 / lambda_param)


def yeojohnson_transform(y: np.ndarray) -> Tuple[np.ndarray, float]:
    """Apply Yeo-Johnson transformation.

    Like Box-Cox but handles negative values. Optimal for data with
    both positive and negative values or exact zeros.

    Args:
        y: Input array (can include negative and zero values)

    Returns:
        Tuple of (transformed array, lambda parameter)
    """
    y = np.asarray(y, dtype=np.float64)
    transformed, lambda_param = yeojohnson(y)
    return transformed, lambda_param


def _yeojohnson_inverse(y: np.ndarray, lambda_param: float) -> np.ndarray:
    """Inverse of Yeo-Johnson transformation.

    Args:
        y: Yeo-Johnson transformed array
        lambda_param: Lambda parameter from forward transformation

    Returns:
        Original scale data
    """
    def _inv_yeojohnson(y_val, lam):
        """Inverse transformation for scalar or array."""
        if np.isclose(lam, 0.0):
            return np.exp(y_val) - 1.0

        # For positive y
        pos_mask = y_val >= 0
        result = np.zeros_like(y_val)

        if np.any(pos_mask):
            result[pos_mask] = (y_val[pos_mask] * lam + 1.0) ** (1.0 / lam)

        # For negative y
        if np.any(~pos_mask):
            neg_y = y_val[~pos_mask]
            result[~pos_mask] = 1.0 - (-(2.0 - lam) * neg_y + 1.0) ** (1.0 / (2.0 - lam))

        return result

    return _inv_yeojohnson(y, lambda_param)


class TransformationGrid:
    """Manager for applying and selecting optimal transformations.

    Applies multiple transformations to a series and can evaluate
    them using cross-validation to select the best performing one.

    Attributes:
        transformation_names: List of transformation names to apply
        results: List of TransformResult objects from last apply()
    """

    def __init__(self, transformation_names: Optional[List[str]] = None):
        """Initialize transformation grid.

        Args:
            transformation_names: List of transformation names to use.
                Default includes: ['identity', 'log', 'sqrt', 'boxcox', 'yeojohnson']
        """
        if transformation_names is None:
            transformation_names = ['identity', 'log', 'sqrt', 'boxcox', 'yeojohnson']

        self.transformation_names = transformation_names
        self.results: List[TransformResult] = []

    def apply(self, y: np.ndarray) -> List[TransformResult]:
        """Apply all configured transformations to series.

        Attempts each transformation and handles failures gracefully.
        For example, sqrt and boxcox will fail on negative data.

        Args:
            y: Input time series array

        Returns:
            List of TransformResult objects for successful transformations
        """
        y = np.asarray(y, dtype=np.float64)
        self.results = []

        # Always try identity
        if 'identity' in self.transformation_names or 'none' in self.transformation_names:
            self.results.append(TransformResult(
                name='identity',
                transform_fn=identity_transform,
                inverse_fn=_identity_inverse,
                params={}
            ))

        # Try log transform
        if 'log' in self.transformation_names:
            try:
                log_y, epsilon = log_transform(y)
                self.results.append(TransformResult(
                    name='log',
                    transform_fn=lambda arr: log_transform(arr, epsilon)[0],
                    inverse_fn=lambda arr: _log_inverse(arr, epsilon),
                    params={'epsilon': float(epsilon)}
                ))
            except (ValueError, RuntimeError) as e:
                warnings.warn(f"Log transform failed: {e}")

        # Try sqrt transform
        if 'sqrt' in self.transformation_names:
            if np.all(y >= 0):
                try:
                    sqrt_y = sqrt_transform(y)
                    self.results.append(TransformResult(
                        name='sqrt',
                        transform_fn=sqrt_transform,
                        inverse_fn=_sqrt_inverse,
                        params={}
                    ))
                except (ValueError, RuntimeError) as e:
                    warnings.warn(f"Sqrt transform failed: {e}")

        # Try Box-Cox
        if 'boxcox' in self.transformation_names:
            if np.all(y > 0):
                try:
                    bc_y, lambda_param = boxcox_transform(y)
                    self.results.append(TransformResult(
                        name='boxcox',
                        transform_fn=lambda arr: boxcox_transform(arr)[0],
                        inverse_fn=lambda arr: _boxcox_inverse(arr, lambda_param),
                        params={'lambda': float(lambda_param)}
                    ))
                except (ValueError, RuntimeError) as e:
                    warnings.warn(f"Box-Cox transform failed: {e}")

        # Try Yeo-Johnson
        if 'yeojohnson' in self.transformation_names:
            try:
                yj_y, lambda_param = yeojohnson_transform(y)
                self.results.append(TransformResult(
                    name='yeojohnson',
                    transform_fn=lambda arr: yeojohnson_transform(arr)[0],
                    inverse_fn=lambda arr: _yeojohnson_inverse(arr, lambda_param),
                    params={'lambda': float(lambda_param)}
                ))
            except (ValueError, RuntimeError) as e:
                warnings.warn(f"Yeo-Johnson transform failed: {e}")

        return self.results

    def select_best(self, y: np.ndarray, cv_folds: int = 5) -> TransformResult:
        """Select best transformation using naive forecast cross-validation.

        Evaluates each transformation by:
        1. Applying transformation to series
        2. Using k-fold cross-validation with naive (persistence) forecast
        3. Computing RMSE in original scale
        4. Selecting transformation with lowest RMSE

        Args:
            y: Input time series array
            cv_folds: Number of cross-validation folds (default: 5)

        Returns:
            TransformResult with lowest RMSE

        Raises:
            ValueError: If no transformations are available or series is too short
        """
        if not self.results:
            raise ValueError("No transformations available. Call apply() first.")

        if len(y) < cv_folds + 1:
            raise ValueError(f"Series too short ({len(y)}) for {cv_folds}-fold CV")

        y = np.asarray(y, dtype=np.float64)
        fold_size = len(y) // cv_folds

        for result in self.results:
            rmses = []

            for fold in range(cv_folds):
                test_start = fold * fold_size
                test_end = test_start + fold_size

                if fold == cv_folds - 1:
                    test_end = len(y)

                train_data = y[:test_start]
                test_data = y[test_start:test_end]

                if len(train_data) == 0:
                    continue

                try:
                    # Transform
                    y_train_transformed = result.transform_fn(train_data)
                    y_test_transformed = result.transform_fn(test_data)

                    # Naive forecast (use last training value)
                    naive_forecast = np.full(len(test_data), y_train_transformed[-1])

                    # Inverse transform for RMSE calculation
                    forecast_original = result.inverse_fn(naive_forecast)
                    test_original = result.inverse_fn(y_test_transformed)

                    # RMSE in original scale
                    rmse = np.sqrt(np.mean((forecast_original - test_original) ** 2))
                    rmses.append(rmse)

                except (ValueError, RuntimeError) as e:
                    warnings.warn(f"CV fold failed for {result.name}: {e}")
                    rmses.append(np.inf)

            if rmses:
                result.rmse = float(np.mean(rmses))
            else:
                result.rmse = np.inf

        # Select transformation with lowest RMSE
        best = min(self.results, key=lambda r: r.rmse if r.rmse is not None else np.inf)
        return best
