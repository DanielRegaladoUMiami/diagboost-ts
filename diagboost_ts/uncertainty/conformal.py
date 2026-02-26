"""Conformal prediction for distribution-free prediction intervals.

This module implements conformal prediction to generate prediction intervals
with guaranteed marginal coverage probability. Unlike parametric methods,
conformal prediction makes no distributional assumptions about the errors.

Reference:
    Vovk, V., Gammerman, A., & Shafer, G. (2005).
    "Algorithmic learning in a random world." Springer.
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
import warnings


def conformal_interval(
    residuals: np.ndarray,
    coverage: float = 0.95
) -> float:
    """Compute conformal prediction interval half-width.

    Uses the conformity score approach: the interval at confidence level
    (1-alpha) has half-width equal to the ceiling((n+1)(1-alpha))-th
    smallest absolute residual.

    Formula: q = ceil((n+1)(1-alpha))-th order statistic of |residuals|
    Interval: [ŷ - q, ŷ + q]

    This guarantees asymptotic coverage of at least (1-alpha) on i.i.d. data.

    Args:
        residuals: Array of model residuals (actual - predicted).
                  Can contain NaN values, which are filtered out.
        coverage: Target coverage level in (0, 1). Default 0.95 (95%).

    Returns:
        Half-width q for prediction interval. Symmetric interval is
        [forecast - q, forecast + q].

    Raises:
        ValueError: If coverage not in (0, 1) or no valid residuals.

    Example:
        >>> residuals = np.array([0.1, -0.05, 0.2, -0.15, 0.08])
        >>> q = conformal_interval(residuals, coverage=0.95)
        >>> print(f"Interval half-width: ±{q:.3f}")
    """
    if not (0 < coverage < 1):
        raise ValueError(f"coverage must be in (0, 1), got {coverage}")

    # Clean residuals: remove NaN and inf values
    residuals_clean = residuals[~np.isnan(residuals)]
    residuals_clean = residuals_clean[~np.isinf(residuals_clean)]

    if len(residuals_clean) == 0:
        raise ValueError("No valid residuals after removing NaN/inf values")

    n = len(residuals_clean)

    if n < 2:
        warnings.warn(
            f"Very few residuals ({n}) for conformal prediction. "
            f"Results may be unreliable."
        )

    # Conformal quantile index
    alpha = 1 - coverage
    # Use ceiling((n+1)(1-alpha)) as per Vovk et al. (2005)
    idx = int(np.ceil((n + 1) * coverage)) - 1
    idx = min(idx, n - 1)  # Ensure valid index
    idx = max(idx, 0)

    # Sort absolute residuals and select quantile
    abs_resid = np.abs(residuals_clean)
    sorted_abs_resid = np.sort(abs_resid)

    return float(sorted_abs_resid[idx])


def horizon_conformal_intervals(
    residuals_by_horizon: Dict[int, np.ndarray],
    coverage: float = 0.95
) -> Dict[int, float]:
    """Compute horizon-specific conformal prediction intervals.

    Different forecast horizons typically have different error distributions.
    This function computes separate conformal intervals for each horizon,
    allowing the interval width to adapt across the forecast range.

    Args:
        residuals_by_horizon: Dictionary mapping horizon index (1, 2, ...)
                             to arrays of residuals at that horizon.
        coverage: Target coverage level in (0, 1). Default 0.95.

    Returns:
        Dictionary {horizon: half_width} with same keys as input.

    Raises:
        ValueError: If coverage not in (0, 1).

    Example:
        >>> resid_by_h = {
        ...     1: np.array([0.1, -0.05, 0.2, -0.15]),
        ...     2: np.array([0.15, -0.08, 0.25, -0.2]),
        ...     3: np.array([0.2, -0.1, 0.3, -0.25])
        ... }
        >>> intervals = horizon_conformal_intervals(resid_by_h, coverage=0.95)
        >>> intervals[1]  # Width for 1-step ahead
        0.2
    """
    if not (0 < coverage < 1):
        raise ValueError(f"coverage must be in (0, 1), got {coverage}")

    if not residuals_by_horizon:
        raise ValueError("residuals_by_horizon cannot be empty")

    intervals = {}
    for h, resid in residuals_by_horizon.items():
        try:
            intervals[h] = conformal_interval(resid, coverage)
        except ValueError as e:
            raise ValueError(
                f"Error processing horizon {h}: {str(e)}"
            )

    return intervals


def compute_prediction_intervals(
    point_forecast: np.ndarray,
    half_widths: Dict[int, float]
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute lower and upper bounds from point forecast and half-widths.

    Applies horizon-specific half-widths to create asymmetric or symmetric
    prediction intervals around the point forecast.

    Args:
        point_forecast: Array of point forecasts of shape (horizon_length,).
        half_widths: Dictionary {horizon_index: half_width}.
                    Horizons indexed from 1.

    Returns:
        Tuple of (lower_bounds, upper_bounds), each of shape (horizon_length,).

    Raises:
        ValueError: If inputs are invalid.

    Example:
        >>> point_forecast = np.array([100.5, 101.2, 102.1])
        >>> half_widths = {1: 2.0, 2: 2.5, 3: 3.0}
        >>> lower, upper = compute_prediction_intervals(point_forecast, half_widths)
        >>> print(lower)  # [98.5, 98.7, 99.1]
        >>> print(upper)  # [102.5, 103.7, 105.1]
    """
    point_forecast = np.asarray(point_forecast, dtype=float)

    if point_forecast.ndim != 1:
        raise ValueError(
            f"point_forecast must be 1D, got shape {point_forecast.shape}"
        )

    if not half_widths:
        raise ValueError("half_widths cannot be empty")

    horizon_len = len(point_forecast)
    lower = np.zeros(horizon_len, dtype=float)
    upper = np.zeros(horizon_len, dtype=float)

    for h in range(horizon_len):
        horizon_idx = h + 1

        # Try to get width for this horizon, fall back to last available
        if horizon_idx in half_widths:
            q = half_widths[horizon_idx]
        else:
            # Use last available width
            q = half_widths.get(max(half_widths.keys()), 0.0)
            if q == 0.0 and len(half_widths) > 0:
                warnings.warn(
                    f"No width for horizon {horizon_idx}, "
                    f"falling back to last available width"
                )

        lower[h] = point_forecast[h] - q
        upper[h] = point_forecast[h] + q

    return lower, upper


def check_coverage(
    actuals: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray
) -> float:
    """Check empirical coverage of prediction intervals.

    Computes the fraction of actual values falling within the intervals.
    With sufficient test data, this should approximate the target coverage.

    Args:
        actuals: Array of actual values of shape (n,).
        lower: Array of lower bounds of shape (n,).
        upper: Array of upper bounds of shape (n,).

    Returns:
        Empirical coverage in [0, 1].

    Raises:
        ValueError: If arrays have mismatched shapes.

    Example:
        >>> actuals = np.array([100.1, 101.5, 102.0])
        >>> lower = np.array([98.5, 98.7, 99.1])
        >>> upper = np.array([102.5, 103.7, 105.1])
        >>> coverage = check_coverage(actuals, lower, upper)
        >>> print(f"Empirical coverage: {coverage:.1%}")
        Empirical coverage: 100.0%
    """
    actuals = np.asarray(actuals, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    if not (len(actuals) == len(lower) == len(upper)):
        raise ValueError(
            f"Array length mismatch: actuals={len(actuals)}, "
            f"lower={len(lower)}, upper={len(upper)}"
        )

    if len(actuals) == 0:
        raise ValueError("Input arrays are empty")

    # Check coverage: actual between lower and upper
    covered = np.sum((actuals >= lower) & (actuals <= upper))
    coverage = covered / len(actuals)

    return float(coverage)


def width_efficiency(
    lower: np.ndarray,
    upper: np.ndarray
) -> float:
    """Compute average interval width (efficiency metric).

    Narrower intervals with same coverage are more efficient.

    Args:
        lower: Array of lower bounds.
        upper: Array of upper bounds.

    Returns:
        Average interval width.

    Raises:
        ValueError: If arrays have mismatched lengths.
    """
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    if len(lower) != len(upper):
        raise ValueError(
            f"Array length mismatch: lower={len(lower)}, upper={len(upper)}"
        )

    widths = upper - lower
    if np.any(widths < 0):
        raise ValueError(
            "Invalid intervals: some upper bounds < lower bounds"
        )

    return float(np.mean(widths))


class ConformalPredictor:
    """Wrapper for conformal prediction with model and residual storage.

    Attributes:
        coverage_: Target coverage level.
        half_widths_: Computed conformal half-widths per horizon.
        calibration_residuals_: Residuals used for calibration.
        _is_fitted: Whether the predictor has been calibrated.
    """

    def __init__(self, coverage: float = 0.95):
        """Initialize conformal predictor.

        Args:
            coverage: Target coverage level in (0, 1).

        Raises:
            ValueError: If coverage not in (0, 1).
        """
        if not (0 < coverage < 1):
            raise ValueError(f"coverage must be in (0, 1), got {coverage}")

        self.coverage_ = coverage
        self.half_widths_ = {}
        self.calibration_residuals_ = None
        self._is_fitted = False

    def fit(
        self,
        residuals_or_dict: Dict[int, np.ndarray] | np.ndarray,
        is_horizon_specific: bool = True
    ):
        """Calibrate conformal predictor on residuals.

        Args:
            residuals_or_dict: Either a Dict[int, np.ndarray] for
                              horizon-specific residuals, or a 1D array
                              for pooled residuals.
            is_horizon_specific: If True, assumes dictionary input with
                                horizon-specific residuals.

        Side effects:
            Sets self.half_widths_ and self._is_fitted.
        """
        if is_horizon_specific and isinstance(residuals_or_dict, dict):
            self.half_widths_ = horizon_conformal_intervals(
                residuals_or_dict,
                coverage=self.coverage_
            )
            self.calibration_residuals_ = residuals_or_dict
        else:
            # Pooled residuals
            residuals = np.asarray(residuals_or_dict, dtype=float)
            q = conformal_interval(residuals, coverage=self.coverage_)
            self.half_widths_ = {1: q}  # Single width for all horizons
            self.calibration_residuals_ = residuals

        self._is_fitted = True

    def predict(
        self,
        point_forecast: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute prediction intervals.

        Args:
            point_forecast: Point forecast array.

        Returns:
            Tuple of (lower_bounds, upper_bounds).

        Raises:
            RuntimeError: If predictor not fitted.
        """
        if not self._is_fitted:
            raise RuntimeError(
                "ConformalPredictor not fitted. Call fit() first."
            )

        return compute_prediction_intervals(point_forecast, self.half_widths_)

    def __repr__(self) -> str:
        status = "fitted" if self._is_fitted else "unfitted"
        return (
            f"ConformalPredictor(coverage={self.coverage_:.2%}, "
            f"status={status})"
        )
