# `reporting/` — Visualizations & Reports

This module provides the visual layer: Bloomberg terminal-inspired theme, premium charts, and the architecture report that explains every decision.

## Files

### `theme.py` — Bloomberg Terminal Theme

Applies a dark professional theme to all matplotlib visualizations.

```python
from diagboost_ts.reporting.theme import apply_diagboost_theme, CYAN, MAGENTA, GOLD

apply_diagboost_theme()  # Sets global matplotlib defaults
```

**Color palette:**

| Constant | Hex | Use |
|----------|-----|-----|
| `DARK_BG` | `#0D1117` | Figure background |
| `PANEL_BG` | `#161B22` | Axes background |
| `CYAN` | `#00D4FF` | Primary accent (forecasts) |
| `MAGENTA` | `#FF006E` | Secondary accent (baselines) |
| `GOLD` | `#FFD700` | Tertiary accent (dividers) |
| `NEON_GREEN` | `#39FF14` | Positive indicators |
| `NEON_ORANGE` | `#FF6600` | Warnings |
| `ELECTRIC_PURPLE` | `#BF00FF` | Special elements |
| `TEXT_PRIMARY` | `#E6EDF3` | Main text |
| `TEXT_SECONDARY` | `#8B949E` | Labels |

### `visualizations.py` — Premium Charts

Professional forecast and diagnostic visualizations.

```python
result.plot_forecast()      # Forecast with 80% and 95% CI bands
result.plot_diagnostics()   # Diagnostic test heatmap across iterations
result.plot_residuals()     # Residual evolution
```

**Available plots:**
- `plot_forecast()` — Historical data + forecast with confidence bands and MASE badge
- `plot_residual_evolution()` — How residuals improve across iterations
- `plot_diagnostic_heatmap()` — Pass/fail matrix for all 7 tests
- `plot_ensemble_weights()` — Model contribution visualization
- `plot_components()` — Trend, seasonal, residual decomposition
- `plot_acf_pacf()` — Autocorrelation diagnostics

### `architecture_report.py` — Interpretability

Generates a rich HTML report documenting every decision made by the algorithm.

```python
result.print_report()  # Displays in Jupyter as formatted HTML
```

The report covers: series profile, transformation choice, differencing order, feature selection rationale, model performance, diagnostic iterations, ensemble decision, and uncertainty method — with visual progress bars and color-coded sections.

This is what makes DiagBoostTS a "no black box" system: every forecast comes with a complete audit trail.
