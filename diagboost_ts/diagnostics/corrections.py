"""Implementation of corrective actions for diagnostic failures.

This module provides the CorrectionEngine class and individual correction
functions that implement each type of corrective action recommended by
the diagnostic battery.

Correction types include:
  - AR correction: Fit autoregressive model to residuals
  - Transform correction: Switch to next transformation in grid
  - Fourier correction: Add seasonal Fourier terms
  - Feature addition: Add correlated exogenous variables
  - Differencing adjustment: Increase fractional differencing
  - GARCH correction: Model volatility clustering
  - Uncertainty switch: Use conformal intervals

Each correction function takes residuals and optional parameters, returns
predicted corrections for validation/test periods.
"""
import numpy as np
import pandas as pd
import warnings
from typing import Optional, Dict, Tuple, List, Any
from dataclasses import dataclass, field
from scipy import signal, stats

warnings.filterwarnings('ignore', category=UserWarning)


@dataclass
class CorrectionLog:
    """Log entry for a correction applied to residuals.

    Attributes:
        correction_type: Type of correction applied
        iteration: Iteration number when applied
        success: Whether the correction was successfully computed
        magnitude: Typical magnitude of the correction (RMS)
        details: Additional metadata about the correction
    """
    correction_type: str
    iteration: int
    success: bool
    magnitude: float
    details: Dict[str, Any] = field(default_factory=dict)


class CorrectionEngine:
    """Orchestrates the application of corrective actions.

    The CorrectionEngine maintains a log of all corrections applied
    and provides a unified interface for applying different correction types.

    Attributes:
        log: List of CorrectionLog entries
    """

    def __init__(self):
        """Initialize the correction engine."""
        self.log: List[CorrectionLog] = []

    def apply_correction(self, correction_type: str,
                        residuals_train: np.ndarray,
                        residuals_val: np.ndarray,
                        **context) -> Tuple[np.ndarray, np.ndarray]:
        """Apply a specified correction to residuals.

        Args:
            correction_type: Type of correction to apply
            residuals_train: Training period residuals
            residuals_val: Validation period residuals
            **context: Additional context (exog variables, config, etc.)

        Returns:
            Tuple of (corrections_train, corrections_val) arrays
        """
        try:
            if correction_type == 'ar_correction':
                train_corr, val_corr = ar_correction(
                    residuals_train, residuals_val,
                    context.get('max_order', 12))
                success = True

            elif correction_type == 'transform_correction':
                # Transform corrections don't return residual corrections
                # They change the base model setup instead
                return np.zeros_like(residuals_train), np.zeros_like(residuals_val)

            elif correction_type == 'fourier_correction':
                train_corr, val_corr = fourier_correction(
                    residuals_train, residuals_val,
                    period=context.get('period', 12))
                success = True

            elif correction_type == 'feature_addition':
                X_exog_train = context.get('X_exog_train')
                X_exog_val = context.get('X_exog_val')
                if X_exog_train is not None and X_exog_val is not None:
                    train_corr, val_corr = feature_addition_correction(
                        residuals_train, residuals_val,
                        X_exog_train, X_exog_val)
                    success = True
                else:
                    train_corr = np.zeros_like(residuals_train)
                    val_corr = np.zeros_like(residuals_val)
                    success = False

            elif correction_type == 'garch_correction':
                train_corr, val_corr = garch_correction(
                    residuals_train, residuals_val)
                success = True

            elif correction_type in ['differencing_adjustment', 'uncertainty_switch']:
                # These don't return residual corrections
                return np.zeros_like(residuals_train), np.zeros_like(residuals_val)

            else:
                train_corr = np.zeros_like(residuals_train)
                val_corr = np.zeros_like(residuals_val)
                success = False

            # Log the correction
            mag = np.sqrt(np.mean(train_corr ** 2)) if success else 0.0
            self.log.append(CorrectionLog(
                correction_type=correction_type,
                iteration=len(self.log),
                success=success,
                magnitude=mag,
                details={'train_len': len(residuals_train), 'val_len': len(residuals_val)}
            ))

            return train_corr, val_corr

        except Exception as e:
            warnings.warn(f"Correction {correction_type} failed: {str(e)}")
            return np.zeros_like(residuals_train), np.zeros_like(residuals_val)

    def get_log_summary(self) -> pd.DataFrame:
        """Get a summary of all corrections applied.

        Returns:
            DataFrame with correction history
        """
        if not self.log:
            return pd.DataFrame()

        rows = []
        for log_entry in self.log:
            rows.append({
                'Type': log_entry.correction_type,
                'Success': log_entry.success,
                'Magnitude': round(log_entry.magnitude, 6),
                'Details': str(log_entry.details),
            })

        return pd.DataFrame(rows)


def ar_correction(residuals_train: np.ndarray,
                  residuals_val: np.ndarray,
                  max_order: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """Apply AR correction to residuals.

    Fits an autoregressive model to training residuals using PACF-guided
    order selection, then predicts corrections for the validation period.

    Args:
        residuals_train: Training residuals
        residuals_val: Validation residuals
        max_order: Maximum AR order to consider (default: 12)

    Returns:
        Tuple of (corrections_train, corrections_val)
    """
    try:
        from statsmodels.tsa.arima.model import ARIMA
        from statsmodels.tsa.stattools import pacf
    except ImportError:
        warnings.warn("statsmodels not found; AR correction returning zeros")
        return np.zeros_like(residuals_train), np.zeros_like(residuals_val)

    try:
        # Determine AR order via PACF
        max_nlags = min(max_order, len(residuals_train) // 4)
        if max_nlags < 1:
            max_nlags = 1
        pacf_vals = pacf(residuals_train, nlags=max_nlags, method='ywmle')
        threshold = 2 / np.sqrt(len(residuals_train))
        ar_order = np.where(np.abs(pacf_vals[1:]) > threshold)[0]
        ar_order = ar_order[0] + 1 if len(ar_order) > 0 else 1
        ar_order = min(ar_order, max_nlags)

        # Fit AR(p) model
        model = ARIMA(residuals_train, order=(ar_order, 0, 0))
        fit = model.fit()

        # Predict corrections — use np.asarray to handle both numpy and pandas
        corrections_train = np.asarray(fit.fittedvalues).flatten()
        forecast = fit.get_forecast(steps=len(residuals_val))
        corrections_val = np.asarray(forecast.predicted_mean).flatten()

        return corrections_train, corrections_val

    except Exception as e:
        warnings.warn(f"AR correction failed: {str(e)}")
        return np.zeros_like(residuals_train), np.zeros_like(residuals_val)


def fourier_correction(residuals_train: np.ndarray,
                       residuals_val: np.ndarray,
                       period: int = 12,
                       max_harmonics: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Apply Fourier correction to residuals.

    Performs spectral analysis on training residuals to identify the dominant
    frequency, then fits sin/cos regression at that frequency to model
    remaining seasonality.

    Args:
        residuals_train: Training residuals
        residuals_val: Validation residuals
        period: Expected period (default: 12 for monthly data)
        max_harmonics: Maximum number of harmonics to include (default: 5)

    Returns:
        Tuple of (corrections_train, corrections_val)
    """
    try:
        # Compute FFT
        fft = np.fft.fft(residuals_train)
        freqs = np.fft.fftfreq(len(residuals_train))
        power = np.abs(fft) ** 2

        # Find dominant frequency
        idx = np.argsort(power)[-max_harmonics:]
        dominant_freq = freqs[idx[0]]

        # Fit Fourier terms
        n_train = len(residuals_train)
        t = np.arange(n_train)

        X = []
        for h in range(1, max_harmonics + 1):
            X.append(np.sin(2 * np.pi * h * dominant_freq * t))
            X.append(np.cos(2 * np.pi * h * dominant_freq * t))

        X = np.column_stack(X)

        # Fit linear model
        coef, _, _, _ = np.linalg.lstsq(X, residuals_train, rcond=None)

        # Predict corrections
        corrections_train = X @ coef

        # Forecast for validation
        n_val = len(residuals_val)
        t_val = np.arange(n_train, n_train + n_val)
        X_val = []
        for h in range(1, max_harmonics + 1):
            X_val.append(np.sin(2 * np.pi * h * dominant_freq * t_val))
            X_val.append(np.cos(2 * np.pi * h * dominant_freq * t_val))

        X_val = np.column_stack(X_val)
        corrections_val = X_val @ coef

        return corrections_train, corrections_val

    except Exception as e:
        warnings.warn(f"Fourier correction failed: {str(e)}")
        return np.zeros_like(residuals_train), np.zeros_like(residuals_val)


def feature_addition_correction(residuals_train: np.ndarray,
                                residuals_val: np.ndarray,
                                X_exog_train: pd.DataFrame,
                                X_exog_val: pd.DataFrame,
                                max_features: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Apply feature addition correction.

    Identifies exogenous variables most correlated with residuals,
    fits a linear model, and returns the predicted correction.

    Args:
        residuals_train: Training residuals
        residuals_val: Validation residuals
        X_exog_train: Training exogenous variables
        X_exog_val: Validation exogenous variables
        max_features: Maximum number of features to add (default: 3)

    Returns:
        Tuple of (corrections_train, corrections_val)
    """
    try:
        n_train = min(len(residuals_train), len(X_exog_train))

        # Find most correlated features
        correlations = {}
        for col in X_exog_train.columns:
            try:
                x_vals = X_exog_train[col].values[:n_train]
                r_vals = residuals_train[:n_train]
                valid = ~(np.isnan(x_vals) | np.isnan(r_vals))
                if valid.sum() > 2:
                    corr = abs(np.corrcoef(x_vals[valid], r_vals[valid])[0, 1])
                    correlations[col] = corr
            except Exception:
                continue

        # Select top features
        top_features = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
        top_features = [f[0] for f in top_features[:max_features]]

        if not top_features:
            return np.zeros_like(residuals_train), np.zeros_like(residuals_val)

        # Fit linear model
        X_selected = X_exog_train[top_features].values[:n_train]
        coef, _, _, _ = np.linalg.lstsq(X_selected, residuals_train[:n_train], rcond=None)

        # Predict corrections
        corrections_train = X_selected @ coef
        # Pad to original length
        corrections_train_full = np.zeros_like(residuals_train)
        corrections_train_full[:n_train] = corrections_train

        # Forecast
        X_val = X_exog_val[top_features].values
        corrections_val = X_val @ coef

        return corrections_train_full, corrections_val

    except Exception as e:
        warnings.warn(f"Feature addition correction failed: {str(e)}")
        return np.zeros_like(residuals_train), np.zeros_like(residuals_val)


def garch_correction(residuals_train: np.ndarray,
                     residuals_val: np.ndarray,
                     p: int = 1,
                     q: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Apply GARCH-type volatility correction.

    Fits a simple GARCH(1,1) model to capture volatility clustering,
    then returns conditional variance as a correction factor.

    Args:
        residuals_train: Training residuals
        residuals_val: Validation residuals
        p: GARCH p parameter (default: 1)
        q: GARCH q parameter (default: 1)

    Returns:
        Tuple of (corrections_train, corrections_val)
    """
    try:
        from arch import arch_model
    except ImportError:
        warnings.warn("arch package not found; GARCH correction returning zeros")
        return np.zeros_like(residuals_train), np.zeros_like(residuals_val)

    try:
        # Fit GARCH model
        model = arch_model(residuals_train, vol='GARCH', p=p, q=q)
        fit = model.fit(disp='off')

        # Get conditional variance
        cond_vol = fit.conditional_volatility.values

        # Return standardized conditional variance as correction
        corrections_train = np.sqrt(cond_vol)

        # Forecast volatility
        forecast = fit.get_forecast(horizon=len(residuals_val))
        cond_vol_val = np.sqrt(forecast.variance.values[-1, :])
        corrections_val = cond_vol_val

        return corrections_train, corrections_val

    except Exception as e:
        warnings.warn(f"GARCH correction failed: {str(e)}")
        return np.zeros_like(residuals_train), np.zeros_like(residuals_val)


def apply_residual_correction(residuals: np.ndarray,
                              correction: np.ndarray,
                              method: str = 'subtract') -> np.ndarray:
    """Apply a computed correction to residuals.

    Args:
        residuals: Original residuals
        correction: Computed correction term
        method: 'subtract' (default) or 'scale'

    Returns:
        Corrected residuals
    """
    if method == 'subtract':
        return residuals - correction
    elif method == 'scale':
        return residuals / (1 + np.abs(correction))
    else:
        return residuals
