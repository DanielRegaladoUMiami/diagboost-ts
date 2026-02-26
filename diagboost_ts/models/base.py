"""Abstract base model interface for DiagBoostTS.

Defines the common interface that all model wrappers must implement.
"""

from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
from typing import Optional, Dict, Any


class BaseModelWrapper(ABC):
    """Abstract base class for all DiagBoostTS model wrappers.

    Subclasses must implement fit(), predict(), and get_fitted_values()
    to integrate any forecasting model into the DiagBoostTS framework.

    Attributes
    ----------
    name : str
        Human-readable name of the model (e.g., 'SARIMAX', 'Prophet').
    is_fitted : bool
        Whether the model has been fit to training data.
    fit_params : dict
        Dictionary of parameters used during fitting.
    """

    def __init__(self, name: str):
        """Initialize the model wrapper.

        Parameters
        ----------
        name : str
            Name of the model.
        """
        self.name = name
        self.is_fitted = False
        self._model = None
        self.fit_params: Dict[str, Any] = {}

    @abstractmethod
    def fit(
        self,
        y_train: np.ndarray,
        exog_train: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> 'BaseModelWrapper':
        """Fit the model to training data.

        Parameters
        ----------
        y_train : np.ndarray
            Univariate time series training data (1D array).
        exog_train : pd.DataFrame, optional
            Exogenous regressors for training set (e.g., Fourier terms).
            Rows correspond to time periods in y_train.
        **kwargs
            Additional model-specific parameters (e.g., order, learning_rate).

        Returns
        -------
        self : BaseModelWrapper
            Returns self for method chaining.

        Notes
        -----
        Subclasses should set self.is_fitted = True after successful fit.
        """
        pass

    @abstractmethod
    def predict(
        self,
        horizon: int,
        exog_future: Optional[pd.DataFrame] = None
    ) -> np.ndarray:
        """Generate point forecasts for the future horizon.

        Parameters
        ----------
        horizon : int
            Number of steps ahead to forecast.
        exog_future : pd.DataFrame, optional
            Exogenous regressors for the forecast horizon.
            Must have shape (horizon, n_features).

        Returns
        -------
        np.ndarray
            Point forecasts of shape (horizon,).

        Raises
        ------
        RuntimeError
            If the model has not been fit.
        """
        pass

    @abstractmethod
    def get_fitted_values(self) -> np.ndarray:
        """Get in-sample fitted values from the training set.

        Returns
        -------
        np.ndarray
            Fitted values (one-step-ahead predictions) on the training set.
            Shape should match the training data used in fit().

        Raises
        ------
        RuntimeError
            If the model has not been fit.

        Notes
        -----
        For models that cannot provide true in-sample fits,
        returning fitted values from a training procedure is acceptable.
        """
        pass

    def get_residuals(self, y_train: np.ndarray) -> np.ndarray:
        """Compute in-sample residuals.

        Computes residuals as the difference between actual training values
        and fitted values. Handles length mismatches by using the last
        min_len samples.

        Parameters
        ----------
        y_train : np.ndarray
            Actual training values.

        Returns
        -------
        np.ndarray
            Residuals (y_train - fitted_values).

        Raises
        ------
        RuntimeError
            If the model has not been fit.
        """
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} has not been fit yet")

        fitted = self.get_fitted_values()
        min_len = min(len(y_train), len(fitted))

        return y_train[-min_len:] - fitted[-min_len:]

    def summary(self) -> Dict[str, Any]:
        """Return a summary of the fitted model.

        Returns
        -------
        dict
            Dictionary containing model metadata:
            - name: str, model name
            - is_fitted: bool, whether model is fitted
            - params: dict, fitting parameters

        Examples
        --------
        >>> model.fit(y_train)
        >>> summary = model.summary()
        >>> summary['is_fitted']
        True
        """
        return {
            'name': self.name,
            'is_fitted': self.is_fitted,
            'params': self.fit_params.copy()
        }

    def __repr__(self) -> str:
        """String representation of the model wrapper."""
        status = "fitted" if self.is_fitted else "not fitted"
        return f"{self.__class__.__name__}(name='{self.name}', status='{status}')"
