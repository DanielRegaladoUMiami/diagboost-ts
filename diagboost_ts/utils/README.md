# `utils/` — Utilities

Helper functions for metrics computation and input validation.

## Files

### `math_utils.py` — Metric Computations

Core mathematical functions used throughout the library.

```python
from diagboost_ts.utils.math_utils import compute_rmse, compute_mae, compute_mase
```

**Functions:**
- `compute_rmse(y_true, y_pred)` — Root Mean Squared Error
- `compute_mae(y_true, y_pred)` — Mean Absolute Error
- `compute_mase(y_true, y_pred, seasonal_period, y_train)` — Mean Absolute Scaled Error
- `compute_mape(y_true, y_pred)` — Mean Absolute Percentage Error
- `compute_smape(y_true, y_pred)` — Symmetric MAPE
- `fractional_diff_weights(d, threshold, max_size)` — Binomial expansion weights for fractional differencing
- `fractional_difference(series, d, threshold)` — Apply fractional differencing to a series

### `validators.py` — Input Validation

Validates user inputs before they enter the pipeline.

```python
from diagboost_ts.utils.validators import validate_series, get_seasonal_period
```

**Functions:**
- `validate_series(y)` — Checks type, length, numeric values, NaN handling
- `validate_exogenous(exog, n)` — Validates exogenous variable shape and alignment
- `validate_future_exogenous(exog_future, horizon)` — Validates future exogenous for forecasting
- `get_seasonal_period(freq)` — Maps frequency string to seasonal period (e.g., `'M'` → 12, `'Q'` → 4)
