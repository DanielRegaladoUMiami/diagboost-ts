# `uncertainty/` — Prediction Intervals

This module provides distribution-free prediction intervals using conformal prediction and conformalized quantile regression.

## Files

### `conformal.py` — Conformal Prediction

Computes prediction intervals without any distributional assumptions.

```python
from diagboost_ts.uncertainty.conformal import conformal_interval

q = conformal_interval(residuals, coverage=0.95)
# q is the half-width: interval = [forecast - q, forecast + q]
```

**How it works:**
1. Collect all out-of-fold residuals from cross-validation
2. Sort the absolute residuals
3. Find the `⌈(n+1)(1-α)⌉`-th smallest value
4. Use this as the interval half-width

**Guarantee:** For exchangeable data, `P(Y_new ∈ interval) ≥ 1 - α` in finite samples. No normality or homoscedasticity assumptions needed.

DiagBoostTS applies **horizon scaling** to these intervals: uncertainty grows with forecast distance as `√h`, reflecting the natural increase in uncertainty for longer horizons.

### `cqr.py` — Conformalized Quantile Regression

Combines quantile regression with conformal calibration for asymmetric intervals that maintain coverage guarantees.

```python
from diagboost_ts.uncertainty.cqr import ConformalizedQuantileRegressor

cqr = ConformalizedQuantileRegressor(coverage=0.95)
cqr.fit(residuals_cal, lower_quantile_preds, upper_quantile_preds)
lower, upper = cqr.predict(forecast, lower_pred, upper_pred)
```

**Why CQR?** Standard conformal intervals are symmetric around the forecast. But real forecast uncertainty is often asymmetric — upside risk may differ from downside risk. CQR trains separate models for the lower and upper quantiles, then calibrates them with conformal scores to maintain the coverage guarantee.

Based on Romano, Patterson & Candes (2019).
