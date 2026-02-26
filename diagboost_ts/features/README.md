# `features/` — Feature Engineering

This module creates the feature set used by the forecasting models: Fourier seasonal terms, lag features, and residual-driven feature discovery.

## Files

### `fourier.py` — Fourier Seasonal Terms

Generates sine and cosine pairs to model seasonality without dummy variables.

```python
from diagboost_ts.features.fourier import FourierFeatures

ff = FourierFeatures(period=12, k=2)
features = ff.fit_transform(n=144)
# Returns DataFrame with columns: sin_1, cos_1, sin_2, cos_2
```

For a seasonal period `m` and `K` harmonics, generates:
- `sin(2πkt/m)` and `cos(2πkt/m)` for `k = 1, ..., K`

Higher `K` captures sharper seasonal patterns but risks overfitting. DiagBoostTS selects the optimal `K` by evaluating each value in `fourier_k_range` via cross-validation.

### `lag_selection.py` — Lag Feature Selection

Selects the most informative lag features using three complementary methods.

```python
from diagboost_ts.features.lag_selection import FeatureSelector

selector = FeatureSelector(max_lags=24, pacf_significance=0.05, mi_threshold_ratio=0.1)
result = selector.select(y, seasonal_period=12)
# result.combined — union of PACF + MI selected lags
```

**Methods:**
- **PACF** (Partial Autocorrelation Function) — Identifies lags with statistically significant partial autocorrelation after controlling for intermediate lags
- **Mutual Information** — Captures nonlinear dependencies between `y_t` and `y_{t-k}` that PACF might miss
- **Granger Causality** — Tests if exogenous variables provide statistically significant predictive power beyond the series' own history

The final lag set is the union of PACF and MI selections, ensuring both linear and nonlinear dependencies are captured.

### `residual_features.py` — Residual-Driven Feature Discovery

A unique DiagBoostTS capability that identifies features explaining model residuals.

After a model is trained, residuals may still correlate with exogenous variables. This module discovers which variables carry unexploited predictive information by computing correlation and mutual information between residuals and each candidate feature.
