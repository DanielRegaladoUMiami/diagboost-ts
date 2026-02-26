"""SARIMAX model wrapper for DiagBoostTS.

Wraps statsmodels.tsa.statespace.SARIMAX to support Fourier regressors
instead of seasonal components.
"""

import warnings
import numpy as np
import pandas as pd
from typing import Optional, Tuple
from .base import BaseModelWrapper

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
except ImportError:
    SARIMAX = None


class SARIMAXWrapper(BaseModelWrapper):
    """SARIMAX model wrapper with Fourier regressor support.

    Uses SARIMAX with exogenous regressors (Fourier terms and lags)
    to capture seasonality and trends without the traditional (P,D,Q,s)
    seasonal component.

    Attributes
    ----------
    name : str
        Default: 'SARIMAX'
    order : Tuple[int, int, int]
        ARIMA order (p, d, q).
    enforce_stationarity : bool
        Whether to enforce stationarity in AR coefficients.
    enforce_invertibility : bool
        Whether to enforce invertibility in MA coefficients.
    """

    def __init__(
        self,
        order: Tuple[int, int, int] = (1, 1, 1),
        enforce_stationarity: bool = True,
        enforce_invertibility: bool = True,
        name: str = 'SARIMAX'
    ):
        """Initialize SARIMAX wrapper.

        Parameters
        ----------
        order : Tuple[int, int, int], optional
            ARIMA order (p, d, q) where:
            - p: autoregressive order
            - d: differencing order
            - q: moving average order
            Default: (1, 1, 1)
        enforce_stationarity : bool, optional
            If True, enforce stationarity in AR coefficients (default: True).
        enforce_invertibility : bool, optional
            If True, enforce invertibility in MA coefficients (default: True).
        name : str, optional
            Model name (default: 'SARIMAX').
        """
        if SARIMAX is None:
            raise ImportError(
                "statsmodels is required for SARIMAXWrapper. "
                "Install it with: pip install statsmodels"
            )

        super().__init__(name=name)
        self.order = order
        self.enforce_stationarity = enforce_stationarity
        self.enforce_invertibility = enforce_invertibility
        self.aic = None
        self.bic = None

    def fit(
        self,
        y_train: np.ndarray,
        exog_train: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> 'SARIMAXWrapper':
        """Fit SARIMAX model to training data.

        Parameters
        ----------
        y_train : np.ndarray
            Univariate training series (1D array).
        exog_train : pd.DataFrame, optional
            Exogenous regressors (Fourier terms, lags, etc.).
            Shape: (len(y_train), n_regressors).
        **kwargs
            Additional parameters passed to SARIMAX.fit():
            - disp: bool, whether to print convergence messages
            - maxiter: int, maximum iterations

        Returns
        -------
        self : SARIMAXWrapper

        Notes
        -----
        Convergence warnings from statsmodels are suppressed to keep
        output clean during cross-validation.
        """
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=UserWarning)

            try:
                self._model = SARIMAX(
                    y_train,
                    exog=exog_train,
                    order=self.order,
                    enforce_stationarity=self.enforce_stationarity,
                    enforce_invertibility=self.enforce_invertibility,
                    disp=False
                )

                # Fit with convergence warnings suppressed
                results = self._model.fit(
                    disp=False,
                    maxiter=kwargs.get('maxiter', 500),
                    low_memory=True
                )

                self._results = results
                self.aic = results.aic
                self.bic = results.bic
                self.is_fitted = True

                self.fit_params = {
                    'order': self.order,
                    'n_obs': len(y_train),
                    'n_exog': exog_train.shape[1] if exog_train is not None else 0,
                    'aic': self.aic,
                    'bic': self.bic
                }

            except Exception as e:
                raise RuntimeError(
                    f"Failed to fit SARIMAX with order {self.order}: {str(e)}"
                )

        return self

    def predict(
        self,
        horizon: int,
        exog_future: Optional[pd.DataFrame] = None
    ) -> np.ndarray:
        """Generate point forecasts.

        Parameters
        ----------
        horizon : int
            Number of steps ahead to forecast.
        exog_future : pd.DataFrame, optional
            Future exogenous regressors. Shape: (horizon, n_regressors).
            Must match the number of regressors used in fit().

        Returns
        -------
        np.ndarray
            Point forecasts of shape (horizon,).

        Raises
        ------
        RuntimeError
            If the model has not been fit.
        ValueError
            If exog_future dimensions don't match expected.
        """
        if not self.is_fitted or self._results is None:
            raise RuntimeError("Model must be fit before calling predict()")

        n_obs = len(self._results.data.endog)
        start_idx = n_obs
        end_idx = n_obs + horizon - 1

        try:
            forecast = self._results.get_forecast(
                steps=horizon,
                exog=exog_future
            )
            predictions = forecast.predicted_mean.values

        except Exception as e:
            raise ValueError(
                f"Prediction failed (horizon={horizon}, "
                f"exog_future shape={exog_future.shape if exog_future is not None else 'None'}): {str(e)}"
            )

        # Ensure output is 1D and float
        return np.asarray(predictions, dtype=np.float64).flatten()

    def get_fitted_values(self) -> np.ndarray:
        """Get in-sample fitted values.

        Returns
        -------
        np.ndarray
            One-step-ahead predictions on the training set.

        Raises
        ------
        RuntimeError
            If the model has not been fit.
        """
        if not self.is_fitted or self._results is None:
            raise RuntimeError("Model must be fit before calling get_fitted_values()")

        fitted = self._results.fittedvalues.values
        return np.asarray(fitted, dtype=np.float64).flatten()

    @staticmethod
    def auto_order(
        y_train: np.ndarray,
        exog_train: Optional[pd.DataFrame] = None,
        max_p: int = 3,
        max_d: int = 2,
        max_q: int = 3,
        criterion: str = 'aic'
    ) -> Tuple[int, int, int]:
        """Find ARIMA order (p, d, q) that minimizes AIC/BIC.

        Performs a grid search over specified ranges of p, d, q.
        This is a simple version; for more advanced selection,
        use auto_arima from pmdarima.

        Parameters
        ----------
        y_train : np.ndarray
            Training series.
        exog_train : pd.DataFrame, optional
            Exogenous regressors.
        max_p : int, optional
            Maximum AR order to test (default: 3).
        max_d : int, optional
            Maximum differencing order to test (default: 2).
        max_q : int, optional
            Maximum MA order to test (default: 3).
        criterion : str, optional
            Information criterion: 'aic' or 'bic' (default: 'aic').

        Returns
        -------
        Tuple[int, int, int]
            Best (p, d, q) order.

        Notes
        -----
        This function can be slow for large ranges. Consider using
        pmdarima.auto_arima() for production use.
        """
        if SARIMAX is None:
            raise ImportError("statsmodels required for auto_order()")

        best_score = np.inf
        best_order = (1, 1, 1)

        for p in range(max_p + 1):
            for d in range(max_d + 1):
                for q in range(max_q + 1):
                    try:
                        with warnings.catch_warnings():
                            warnings.filterwarnings('ignore')

                            model = SARIMAX(
                                y_train,
                                exog=exog_train,
                                order=(p, d, q),
                                disp=False
                            )
                            results = model.fit(disp=False, maxiter=300)

                            score = results.aic if criterion == 'aic' else results.bic

                            if score < best_score:
                                best_score = score
                                best_order = (p, d, q)

                    except Exception:
                        # Skip failed models
                        continue

        return best_order

    def summary(self) -> dict:
        """Return model summary including fit statistics.

        Returns
        -------
        dict
            Contains name, is_fitted, params, and fit statistics.
        """
        summary = super().summary()
        if self.is_fitted:
            summary.update({
                'aic': self.aic,
                'bic': self.bic
            })
        return summary
