"""Prophet model wrapper for DiagBoostTS.

Wraps facebook's Prophet to use Fourier terms as external regressors
instead of Prophet's built-in seasonality components.
"""

import warnings
import logging
import numpy as np
import pandas as pd
from typing import Optional
from .base import BaseModelWrapper

try:
    from prophet import Prophet
except ImportError:
    Prophet = None


class ProphetWrapper(BaseModelWrapper):
    """Prophet model wrapper with Fourier regressor support.

    Disables Prophet's built-in seasonality and holidays to use
    Fourier terms and external regressors instead. This allows
    fine-grained control over the seasonal component.

    Attributes
    ----------
    name : str
        Default: 'Prophet'
    growth : str
        Type of growth ('linear', 'logistic', or 'flat').
    changepoint_prior_scale : float
        Controls flexibility of trend changepoints.
    interval_width : float
        Prediction interval width (0.95 = 95% confidence).
    """

    def __init__(
        self,
        growth: str = 'linear',
        changepoint_prior_scale: float = 0.05,
        interval_width: float = 0.95,
        name: str = 'Prophet'
    ):
        """Initialize Prophet wrapper.

        Parameters
        ----------
        growth : str, optional
            Type of growth: 'linear', 'logistic', or 'flat' (default: 'linear').
        changepoint_prior_scale : float, optional
            Controls trend changepoint flexibility (default: 0.05).
            Higher values allow more flexible trends.
        interval_width : float, optional
            Width for prediction intervals (default: 0.95).
        name : str, optional
            Model name (default: 'Prophet').

        Raises
        ------
        ImportError
            If Prophet is not installed.
        """
        if Prophet is None:
            raise ImportError(
                "Prophet is required for ProphetWrapper. "
                "Install it with: pip install pystan prophet "
                "or pip install cmdstanpy && pip install prophet"
            )

        super().__init__(name=name)
        self.growth = growth
        self.changepoint_prior_scale = changepoint_prior_scale
        self.interval_width = interval_width
        self._future_df = None
        self._last_date = None

    def fit(
        self,
        y_train: np.ndarray,
        exog_train: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> 'ProphetWrapper':
        """Fit Prophet model to training data.

        Parameters
        ----------
        y_train : np.ndarray
            Univariate training series (1D array). Assumed to be
            uniformly spaced in time with daily or higher frequency.
        exog_train : pd.DataFrame, optional
            Exogenous regressors (Fourier terms, external features).
            Should have index as datetime and columns as regressor names.
        **kwargs
            Additional parameters passed to Prophet():
            - yearly_seasonality: bool
            - weekly_seasonality: bool
            - daily_seasonality: bool
            - seasonality_prior_scale: float
            - etc.

        Returns
        -------
        self : ProphetWrapper

        Notes
        -----
        - Prophet requires a datetime index. If y_train is 1D array,
          a default daily frequency starting from 2020-01-01 is created.
        - Built-in seasonalities (yearly, weekly, daily) are disabled
          to allow Fourier regressors to handle seasonality.
        - Prophet's verbose logging is suppressed.
        """
        # Suppress Prophet's verbose output
        logging.getLogger('prophet').setLevel(logging.WARNING)

        try:
            # Convert y_train to DataFrame with datetime index if needed
            if isinstance(y_train, np.ndarray):
                n = len(y_train)
                dates = pd.date_range('2020-01-01', periods=n, freq='D')
                df = pd.DataFrame({
                    'ds': dates,
                    'y': y_train
                })
            else:
                raise TypeError("y_train must be a numpy array")

            # Add exogenous regressors to dataframe
            if exog_train is not None:
                if len(exog_train) != len(df):
                    raise ValueError(
                        f"exog_train must have same length as y_train "
                        f"({len(exog_train)} != {len(df)})"
                    )
                # Ensure exog_train has same index as df
                exog_train = exog_train.reset_index(drop=True)
                for col in exog_train.columns:
                    df[col] = exog_train[col].values

            # Initialize Prophet with disabled seasonality
            self._model = Prophet(
                growth=self.growth,
                changepoint_prior_scale=self.changepoint_prior_scale,
                interval_width=self.interval_width,
                yearly_seasonality=False,
                weekly_seasonality=False,
                daily_seasonality=False,
                seasonality_mode='additive'
            )

            # Add exogenous regressors
            if exog_train is not None:
                for col in exog_train.columns:
                    self._model.add_regressor(col)

            # Suppress Prophet's output during fit
            import io, contextlib
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore')
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    try:
                        self._model.fit(df, verbose=False)
                    except TypeError:
                        # Newer cmdstanpy doesn't accept verbose in .optimize()
                        # Re-create Prophet since it can only be fit once
                        self._model = Prophet(
                            growth=self.growth,
                            changepoint_prior_scale=self.changepoint_prior_scale,
                            interval_width=self.interval_width,
                            yearly_seasonality=False,
                            weekly_seasonality=False,
                            daily_seasonality=False,
                            seasonality_mode='additive'
                        )
                        if exog_train is not None:
                            for col in exog_train.columns:
                                self._model.add_regressor(col)
                        self._model.fit(df)

            self._df_train = df.copy()
            self._last_date = df['ds'].iloc[-1]
            self.is_fitted = True

            self.fit_params = {
                'growth': self.growth,
                'changepoint_prior_scale': self.changepoint_prior_scale,
                'n_obs': len(y_train),
                'n_exog': exog_train.shape[1] if exog_train is not None else 0
            }

        except Exception as e:
            raise RuntimeError(f"Failed to fit Prophet model: {str(e)}")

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
            Number of steps ahead to forecast (daily steps).
        exog_future : pd.DataFrame, optional
            Future exogenous regressors. Shape: (horizon, n_regressors).
            Should have the same columns as exog_train used in fit().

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
        if not self.is_fitted or self._model is None:
            raise RuntimeError("Model must be fit before calling predict()")

        # Create future dates
        dates = pd.date_range(
            start=self._last_date + pd.Timedelta(days=1),
            periods=horizon,
            freq='D'
        )
        future_df = pd.DataFrame({'ds': dates})

        # Add exogenous regressors
        if exog_future is not None:
            if len(exog_future) != horizon:
                raise ValueError(
                    f"exog_future must have {horizon} rows, got {len(exog_future)}"
                )
            exog_future = exog_future.reset_index(drop=True)
            for col in exog_future.columns:
                future_df[col] = exog_future[col].values

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore')
                forecast = self._model.predict(future_df)

            predictions = forecast['yhat'].values

        except Exception as e:
            raise ValueError(
                f"Prediction failed (horizon={horizon}): {str(e)}"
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
        if not self.is_fitted or self._model is None:
            raise RuntimeError("Model must be fit before calling get_fitted_values()")

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore')
                forecast = self._model.predict(self._df_train[['ds']])

            # Handle exogenous regressors in training data
            for col in self._df_train.columns:
                if col not in ['ds', 'y'] and col in self._model.extra_regressors:
                    forecast[col] = self._df_train[col].values

            fitted = forecast['yhat'].values

        except Exception as e:
            raise RuntimeError(f"Failed to get fitted values: {str(e)}")

        return np.asarray(fitted, dtype=np.float64).flatten()

    def summary(self) -> dict:
        """Return model summary.

        Returns
        -------
        dict
            Contains name, is_fitted, params, and Prophet-specific info.
        """
        summary = super().summary()
        if self.is_fitted and self._model is not None:
            summary.update({
                'growth': self.growth,
                'n_changepoints': len(self._model.changepoints)
            })
        return summary
