# `models/` — Forecasting Model Wrappers

This module provides a unified interface for multiple forecasting models. All models subclass `BaseModelWrapper` and implement `fit()`, `predict()`, and `get_fitted_values()`.

## Files

### `base.py` — Abstract Base Class

Defines the common interface that all model wrappers must implement.

```python
class BaseModelWrapper(ABC):
    @abstractmethod
    def fit(self, y_train, exog_train=None, **kwargs) -> self

    @abstractmethod
    def predict(self, horizon, exog_future=None) -> np.ndarray

    @abstractmethod
    def get_fitted_values(self) -> np.ndarray
```

### `sarimax_wrapper.py` — SARIMAX

Wraps `statsmodels.tsa.statespace.SARIMAX` with automatic order selection and Fourier regressor support.

```python
from diagboost_ts.models.sarimax_wrapper import SARIMAXWrapper

model = SARIMAXWrapper(order=(1,0,1))
model.fit(y_train, exog_train=fourier_features)
forecast = model.predict(horizon=12, exog_future=fourier_future)
```

**Design decision:** DiagBoostTS disables SARIMAX's built-in seasonal component `(P,D,Q,m)` and uses Fourier regressors instead. This provides more flexible seasonal modeling with fewer parameters and better handling of multiple seasonal patterns.

The `auto_order()` static method performs grid search over `(p,d,q)` combinations using AIC/BIC criteria.

### `prophet_wrapper.py` — Facebook Prophet

Wraps Facebook's Prophet with external regressor support and suppressed built-in seasonality.

```python
from diagboost_ts.models.prophet_wrapper import ProphetWrapper

model = ProphetWrapper(growth='linear', changepoint_prior_scale=0.05)
model.fit(y_train, exog_train=fourier_features)
forecast = model.predict(horizon=12)
```

Like SARIMAX, Prophet's built-in seasonality is disabled in favor of Fourier regressors for consistency across models.

**Requires:** `pip install prophet` (optional dependency).

### `bsts_wrapper.py` — Bayesian Structural Time Series

Wraps Bayesian structural time series models with multiple backends.

```python
from diagboost_ts.models.bsts_wrapper import BSTSWrapper

model = BSTSWrapper(n_samples=1000, seasonal_period=12)
model.fit(y_train)
```

**Backends (in priority order):**
1. **PyMC** — Full Bayesian inference via NUTS sampler
2. **NumPyro** — JAX-accelerated Bayesian inference
3. **Fallback** — STL decomposition + Bayesian Ridge regression (always available)

**Requires:** `pip install pymc` or `pip install numpyro` (optional).

## Adding a New Model

1. Create a new file in this directory
2. Subclass `BaseModelWrapper`
3. Implement `fit()`, `predict()`, and `get_fitted_values()`
4. Register the model name in `core/engine.py` `_create_model()` method
5. Add to the `models` list in `DiagBoostConfig`
