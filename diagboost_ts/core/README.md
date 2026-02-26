# `core/` — Engine & Configuration

This module contains the main orchestrator and configuration for DiagBoostTS.

## Files

### `engine.py` — DiagBoostTS Engine

The central class that runs the entire 10-phase pipeline. This is the only class most users need to interact with.

```python
from diagboost_ts import DiagBoostTS

engine = DiagBoostTS(y, freq='M', config='quick')
result = engine.fit(horizon=12)
```

**Key classes:**

- **`DiagBoostTS`** — Main entry point. Accepts a time series array, frequency string, and configuration. The `fit()` method runs all 10 phases and returns a `DiagBoostResult`.

- **`DiagBoostResult`** — Immutable result object containing forecasts, prediction intervals, cross-validation metrics, the diagnostic grid, ensemble weights, and the full architecture report. Provides `summary()`, `print_report()`, `display_diagnostics()`, and plotting methods.

**Internal flow:**

1. Validates input and profiles the series (Phase 0)
2. Selects optimal transformation and fractional differencing order (Phase 1)
3. Engineers features: Fourier terms, lag selection (Phase 2)
4. Sets up cross-validation folds (Phase 3)
5. Trains each model with the diagnostic-correction loop (Phases 4–6)
6. Builds ensemble with correlation analysis and MCS (Phase 7)
7. Computes conformal prediction intervals (Phase 8)
8. Optional Bayesian layer (Phase 9)
9. Generates final forecast and architecture report (Phase 10)

### `config.py` — DiagBoostConfig

A `dataclass` with 50+ parameters controlling every aspect of the pipeline. Users can either use `config='quick'` for sensible defaults or create a custom `DiagBoostConfig` for full control.

```python
from diagboost_ts import DiagBoostConfig

config = DiagBoostConfig(
    horizon=12,
    freq='M',
    models=['sarimax', 'prophet'],
    max_iterations=8,
    cv_n_folds=5,
)
```

Parameters are grouped into: Core, Algorithm, Preprocessing, Features, Cross-Validation, Models, Ensemble, Uncertainty, and Diagnostics. See [`docs/api_reference.md`](../../docs/api_reference.md) for the complete list.
