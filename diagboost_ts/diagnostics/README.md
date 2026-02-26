# `diagnostics/` — Statistical Tests, Decision Matrix & Corrections

This is the **brain** of DiagBoostTS. After each model prediction, this module diagnoses what's wrong with the residuals and applies targeted corrections.

## Files

### `battery.py` — Diagnostic Battery

Runs 7 statistical tests on model residuals to identify specific pathologies.

```python
from diagboost_ts.diagnostics.battery import run_diagnostic_battery

result = run_diagnostic_battery(residuals, exog=None, config={
    'ljung_box_alpha': 0.05,
    'shapiro_alpha': 0.05,
    'breusch_pagan_alpha': 0.05,
    'arch_alpha': 0.05,
    'acf_lag1_threshold': 0.3,
})
print(result.all_pass)        # True if residuals are white noise
print(result.priority_action) # e.g., 'ar_correction'
```

**The 7 tests:**

| # | Test | Detects | Correction |
|---|------|---------|------------|
| 1 | Ljung-Box | Autocorrelation | AR correction |
| 2 | ACF lag-1 | Serial dependence | AR correction |
| 3 | ADF | Non-stationarity | Differencing adjustment |
| 4 | Breusch-Pagan | Heteroscedasticity | Transform correction |
| 5 | ARCH | Volatility clustering | GARCH correction |
| 6 | Exog correlation | Unexplained signal | Feature addition |
| 7 | Shapiro-Wilk | Non-normality | Uncertainty switch |

Priority ordering addresses the most impactful issues first. See [`docs/diagnostics.md`](../../docs/diagnostics.md) for the full rationale.

### `decision_matrix.py` — Action Mapping

Maps diagnostic failures to corrective actions with priority ordering.

Each `CorrectionAction` has a name, priority level, target parameters, and human-readable description. The decision matrix ensures the algorithm always knows what to do next based on diagnostic results.

### `corrections.py` — Correction Implementations

Implements the actual corrections applied to residuals.

```python
from diagboost_ts.diagnostics.corrections import CorrectionEngine

engine = CorrectionEngine()
train_corr, val_corr = engine.apply_correction(
    'ar_correction', residuals_train, residuals_val, period=12
)
```

**Correction types:**
- **AR correction** — Fits ARIMA(p,0,0) on residuals where `p` is selected by PACF
- **GARCH correction** — Fits GARCH(1,1) for volatility modeling
- **Feature addition** — Adds exogenous variables correlated with residuals
- **Fourier correction** — FFT-based seasonal terms for residual seasonality
- **Transform correction** — Switches variance-stabilizing transformation
- **Differencing adjustment** — Increases fractional d
- **Uncertainty switch** — Moves to conformal prediction intervals

### `residual_grid.py` — Iteration Tracking

Maintains the complete audit trail across all diagnostic iterations.

```python
grid_df = result.residual_grid
# DataFrame with columns: Iter, Window, Model, RMSE, MAE, MASE,
#   LB_p, SW_p, ADF_p, BP_p, ACF₁, ARCH_p, Exog_ρ, Action, Δ%
```

Every row records one iteration: the metrics, all 7 test p-values, the action taken, and the RMSE improvement percentage. This provides full transparency into every decision the algorithm made.
