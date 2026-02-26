"""Conformalized Quantile Regression (CQR).

Combines quantile regression's asymmetric interval shape with conformal
prediction's distribution-free coverage guarantee. Addresses the limitation
of standard quantile regression (which can have miscalibrated coverage) by
using conformal calibration on a holdout set.

Reference:
    Romano, Y., Patterson, E., & Candès, E. J. (2019).
    "Conformalized Quantile Regression." NeurIPS, 32.
"""

import numpy as np
from typing import Tuple, Optional, Union
import warnings


def fit_quantile_models(
    y_train: np.ndarray,
    X_train: np.ndarray,
    tau_lo: float = 0.05,
    tau_hi: float = 0.95,
    method: str = 'sklearn'
) -> Tuple:
    """Fit quantile regression models for lower and upper quantiles.

    Trains separate gradient boosting regressors for the lower and upper
    quantiles of the conditional distribution of y given X.

    Args:
        y_train: Target values of shape (n_train,).
        X_train: Features of shape (n_train, n_features).
        tau_lo: Lower quantile level in (0, 1). Default 0.05 (5th percentile).
        tau_hi: Upper quantile level in (0, 1). Default 0.95 (95th percentile).
        method: 'sklearn' for GradientBoostingRegressor, 'statsmodels' for
               statsmodels QuantReg. Default 'sklearn'.

    Returns:
        Tuple of (model_lo, model_hi) fitted quantile regression models.

    Raises:
        ValueError: If tau_lo >= tau_hi or values outside (0, 1).
        ImportError: If required package is not installed.

    Example:
        >>> X_train = np.random.randn(100, 5)
        >>> y_train = np.random.randn(100)
        >>> m_lo, m_hi = fit_quantile_models(y_train, X_train)
        >>> pred_lo = m_lo.predict(X_train[:5])
        >>> pred_hi = m_hi.predict(X_train[:5])
    """
    if not (0 < tau_lo < tau_hi < 1):
        raise ValueError(
            f"Must have 0 < tau_lo < tau_hi < 1, "
            f"got tau_lo={tau_lo}, tau_hi={tau_hi}"
        )

    y_train = np.asarray(y_train, dtype=float)
    X_train = np.asarray(X_train, dtype=float)

    if len(y_train) != len(X_train):
        raise ValueError(
            f"Length mismatch: y_train has {len(y_train)} samples, "
            f"X_train has {len(X_train)} samples"
        )

    if method == 'sklearn':
        try:
            from sklearn.ensemble import GradientBoostingRegressor
        except ImportError:
            raise ImportError(
                "scikit-learn is required for quantile regression. "
                "Install with: pip install scikit-learn"
            )

        model_lo = GradientBoostingRegressor(
            loss='quantile',
            alpha=tau_lo,
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
        model_lo.fit(X_train, y_train)

        model_hi = GradientBoostingRegressor(
            loss='quantile',
            alpha=tau_hi,
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
        model_hi.fit(X_train, y_train)

        return model_lo, model_hi

    elif method == 'statsmodels':
        try:
            from statsmodels.regression.quantile_regression import QuantReg
        except ImportError:
            raise ImportError(
                "statsmodels is required for QuantReg method. "
                "Install with: pip install statsmodels"
            )

        # Add intercept for statsmodels
        X_with_const = np.column_stack([np.ones(len(X_train)), X_train])

        model_lo = QuantReg(y_train, X_with_const).fit(q=tau_lo, p_tol=1e-5)
        model_hi = QuantReg(y_train, X_with_const).fit(q=tau_hi, p_tol=1e-5)

        return model_lo, model_hi

    else:
        raise ValueError(
            f"method must be 'sklearn' or 'statsmodels', got {method}"
        )


def cqr_calibrate(
    y_cal: np.ndarray,
    pred_lo_cal: np.ndarray,
    pred_hi_cal: np.ndarray,
    alpha: float = 0.05
) -> float:
    """Compute conformal quantile calibration constant.

    Computes the (1-alpha)-quantile of conformity scores to determine
    how much to expand the quantile regression intervals.

    Conformity score: s_i = max(pred_lo - y_i, y_i - pred_hi)

    Args:
        y_cal: Actual values on calibration set of shape (n_cal,).
        pred_lo_cal: Lower quantile predictions on calibration set.
        pred_hi_cal: Upper quantile predictions on calibration set.
        alpha: Miscoverage level in (0, 1). Default 0.05 (95% coverage).

    Returns:
        Adjustment constant q_adj >= 0. Adjusted intervals are
        [pred_lo - q_adj, pred_hi + q_adj].

    Raises:
        ValueError: If alpha not in (0, 1) or array shapes mismatch.

    Example:
        >>> y_cal = np.array([1.0, 2.0, 3.0, 4.0])
        >>> pred_lo_cal = np.array([0.8, 1.8, 2.8, 3.8])
        >>> pred_hi_cal = np.array([1.2, 2.2, 3.2, 4.2])
        >>> q_adj = cqr_calibrate(y_cal, pred_lo_cal, pred_hi_cal, alpha=0.05)
        >>> print(f"Adjustment: {q_adj:.4f}")
    """
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    y_cal = np.asarray(y_cal, dtype=float)
    pred_lo_cal = np.asarray(pred_lo_cal, dtype=float)
    pred_hi_cal = np.asarray(pred_hi_cal, dtype=float)

    if not (len(y_cal) == len(pred_lo_cal) == len(pred_hi_cal)):
        raise ValueError(
            f"Array length mismatch: y_cal={len(y_cal)}, "
            f"pred_lo={len(pred_lo_cal)}, pred_hi={len(pred_hi_cal)}"
        )

    if len(y_cal) < 2:
        raise ValueError(
            f"Need at least 2 calibration samples, got {len(y_cal)}"
        )

    # Conformity scores: measure of how far actual is from interval
    score_lo = pred_lo_cal - y_cal  # Negative if y > pred_lo
    score_hi = y_cal - pred_hi_cal  # Negative if y < pred_hi
    conformity_scores = np.maximum(score_lo, score_hi)

    # Add 1 to sample size for Vovk's coverage guarantee
    n_cal = len(y_cal)
    quantile_level = np.ceil((n_cal + 1) * (1 - alpha)) / (n_cal + 1)
    quantile_level = min(quantile_level, 1.0)

    # Compute (1-alpha)-quantile of conformity scores
    q_adj = np.quantile(conformity_scores, quantile_level)

    return float(q_adj)


def cqr_predict(
    pred_lo: np.ndarray,
    pred_hi: np.ndarray,
    q_adj: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Adjust quantile regression intervals using conformal constant.

    Expands both sides of the interval by q_adj to achieve marginal
    coverage guarantee.

    Args:
        pred_lo: Lower quantile predictions of shape (n,).
        pred_hi: Upper quantile predictions of shape (n,).
        q_adj: Adjustment constant from cqr_calibrate().

    Returns:
        Tuple of (adjusted_lower, adjusted_upper).

    Raises:
        ValueError: If array shapes mismatch or q_adj < 0.

    Example:
        >>> pred_lo = np.array([0.8, 1.8, 2.8])
        >>> pred_hi = np.array([1.2, 2.2, 3.2])
        >>> q_adj = 0.5
        >>> lower, upper = cqr_predict(pred_lo, pred_hi, q_adj)
        >>> print(lower)  # [0.3, 1.3, 2.3]
        >>> print(upper)  # [1.7, 2.7, 3.7]
    """
    if q_adj < 0:
        raise ValueError(f"q_adj must be non-negative, got {q_adj}")

    pred_lo = np.asarray(pred_lo, dtype=float)
    pred_hi = np.asarray(pred_hi, dtype=float)

    if len(pred_lo) != len(pred_hi):
        raise ValueError(
            f"Length mismatch: pred_lo has {len(pred_lo)} samples, "
            f"pred_hi has {len(pred_hi)} samples"
        )

    adjusted_lo = pred_lo - q_adj
    adjusted_hi = pred_hi + q_adj

    return adjusted_lo, adjusted_hi


class ConformizedQuantileRegressor:
    """Conformalized Quantile Regression model.

    Combines quantile regression with conformal calibration to produce
    prediction intervals with guaranteed marginal coverage.

    Attributes:
        alpha: Miscoverage level (1 - target_coverage).
        tau_lo: Lower quantile level.
        tau_hi: Upper quantile level.
        model_lo_: Fitted lower quantile model.
        model_hi_: Fitted upper quantile model.
        q_adj_: Calibration adjustment constant.
        coverage_on_cal_: Empirical coverage on calibration set.
        method_: Quantile regression method ('sklearn' or 'statsmodels').
        _is_fitted: Whether the model has been fitted.

    Example:
        >>> from sklearn.datasets import make_regression
        >>> X, y = make_regression(n_samples=200, n_features=5, noise=10)
        >>> X_train, X_cal = X[:100], X[100:150]
        >>> y_train, y_cal = y[:100], y[100:150]
        >>> X_test, y_test = X[150:], y[150:]
        >>>
        >>> cqr = ConformizedQuantileRegressor(alpha=0.05)
        >>> cqr.fit(y_train, X_train, y_cal, X_cal)
        >>> lower, upper = cqr.predict(X_test)
        >>> coverage = np.mean((y_test >= lower) & (y_test <= upper))
    """

    def __init__(
        self,
        alpha: float = 0.05,
        tau_lo: float = 0.05,
        tau_hi: float = 0.95,
        method: str = 'sklearn'
    ):
        """Initialize CQR model.

        Args:
            alpha: Miscoverage level in (0, 1). Target coverage = 1 - alpha.
                  Default 0.05 (95% coverage).
            tau_lo: Lower quantile level in (0, 1). Default 0.05.
            tau_hi: Upper quantile level in (0, 1). Default 0.95.
            method: 'sklearn' or 'statsmodels'. Default 'sklearn'.

        Raises:
            ValueError: If parameters invalid.
        """
        if not (0 < alpha < 1):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if not (0 < tau_lo < tau_hi < 1):
            raise ValueError(
                f"Must have 0 < tau_lo < tau_hi < 1, "
                f"got tau_lo={tau_lo}, tau_hi={tau_hi}"
            )

        self.alpha = alpha
        self.tau_lo = tau_lo
        self.tau_hi = tau_hi
        self.method_ = method

        self.model_lo_ = None
        self.model_hi_ = None
        self.q_adj_ = 0.0
        self.coverage_on_cal_ = None
        self._is_fitted = False

    def fit(
        self,
        y_train: np.ndarray,
        X_train: np.ndarray,
        y_cal: np.ndarray,
        X_cal: np.ndarray
    ):
        """Fit CQR model on training and calibration data.

        Two-step procedure:
        1. Fit quantile regression models on training data
        2. Calibrate using conformal method on calibration data

        Args:
            y_train: Training targets of shape (n_train,).
            X_train: Training features of shape (n_train, n_features).
            y_cal: Calibration targets of shape (n_cal,).
            X_cal: Calibration features of shape (n_cal, n_features).

        Raises:
            ValueError: If data shapes invalid.

        Side effects:
            Sets model_lo_, model_hi_, q_adj_, coverage_on_cal_, _is_fitted.
        """
        y_train = np.asarray(y_train, dtype=float)
        X_train = np.asarray(X_train, dtype=float)
        y_cal = np.asarray(y_cal, dtype=float)
        X_cal = np.asarray(X_cal, dtype=float)

        if len(y_train) != len(X_train):
            raise ValueError(
                f"Training data size mismatch: y_train={len(y_train)}, "
                f"X_train={len(X_train)}"
            )
        if len(y_cal) != len(X_cal):
            raise ValueError(
                f"Calibration data size mismatch: y_cal={len(y_cal)}, "
                f"X_cal={len(X_cal)}"
            )

        # Step 1: Fit quantile regression models
        self.model_lo_, self.model_hi_ = fit_quantile_models(
            y_train, X_train,
            tau_lo=self.tau_lo,
            tau_hi=self.tau_hi,
            method=self.method_
        )

        # Step 2: Make predictions on calibration set
        pred_lo_cal = self._predict_quantile(X_cal, 'lower')
        pred_hi_cal = self._predict_quantile(X_cal, 'upper')

        # Step 3: Calibrate
        self.q_adj_ = cqr_calibrate(
            y_cal, pred_lo_cal, pred_hi_cal,
            alpha=self.alpha
        )

        # Step 4: Compute calibration coverage for diagnostics
        adjusted_lo, adjusted_hi = cqr_predict(
            pred_lo_cal, pred_hi_cal, self.q_adj_
        )
        covered = np.sum((y_cal >= adjusted_lo) & (y_cal <= adjusted_hi))
        self.coverage_on_cal_ = covered / len(y_cal)

        self._is_fitted = True

    def predict(
        self,
        X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict with CQR intervals.

        Args:
            X: Features of shape (n, n_features).

        Returns:
            Tuple of (lower_bounds, upper_bounds), each of shape (n,).

        Raises:
            RuntimeError: If model not fitted.
            ValueError: If X has invalid shape.
        """
        if not self._is_fitted:
            raise RuntimeError(
                "ConformizedQuantileRegressor not fitted. Call fit() first."
            )

        X = np.asarray(X, dtype=float)

        pred_lo = self._predict_quantile(X, 'lower')
        pred_hi = self._predict_quantile(X, 'upper')

        adjusted_lo, adjusted_hi = cqr_predict(
            pred_lo, pred_hi, self.q_adj_
        )

        return adjusted_lo, adjusted_hi

    def _predict_quantile(
        self,
        X: np.ndarray,
        quantile: str
    ) -> np.ndarray:
        """Internal: predict using appropriate quantile model.

        Args:
            X: Features.
            quantile: 'lower' or 'upper'.

        Returns:
            Quantile predictions.
        """
        X = np.asarray(X, dtype=float)

        model = self.model_lo_ if quantile == 'lower' else self.model_hi_

        if self.method_ == 'sklearn':
            return model.predict(X)

        elif self.method_ == 'statsmodels':
            X_with_const = np.column_stack([np.ones(len(X)), X])
            return model.predict(X_with_const)

        else:
            raise RuntimeError(f"Unknown method: {self.method_}")

    def summary(self) -> str:
        """Return summary of fitted CQR model.

        Returns:
            Formatted string with model details and calibration results.
        """
        if not self._is_fitted:
            return "ConformizedQuantileRegressor not fitted"

        lines = [
            "ConformizedQuantileRegressor Summary",
            "=" * 50,
            f"Target coverage: {(1 - self.alpha):.1%}",
            f"Lower quantile (τ_lo): {self.tau_lo:.2%}",
            f"Upper quantile (τ_hi): {self.tau_hi:.2%}",
            f"Calibration adjustment (q_adj): {self.q_adj_:.6f}",
            f"Empirical coverage on calibration set: {self.coverage_on_cal_:.1%}",
            f"Method: {self.method_}",
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        status = "fitted" if self._is_fitted else "unfitted"
        return (
            f"ConformizedQuantileRegressor(alpha={self.alpha}, "
            f"tau_lo={self.tau_lo}, tau_hi={self.tau_hi}, "
            f"method='{self.method_}', status={status})"
        )
