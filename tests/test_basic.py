"""Basic smoke tests for DiagBoostTS.

These tests verify that the library can be imported, configured,
and run without errors on synthetic data.
"""

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_series():
    """Generate a synthetic monthly series with trend + seasonality + noise."""
    np.random.seed(42)
    n = 144
    t = np.arange(n)
    trend = 100 + 2.5 * t
    seasonal = 30 * np.sin(2 * np.pi * t / 12) + 15 * np.cos(2 * np.pi * 2 * t / 12)
    noise = np.random.normal(0, 8, n)
    return trend + seasonal + noise


# ---------------------------------------------------------------------------
# Import Tests
# ---------------------------------------------------------------------------

class TestImports:
    """Verify all modules can be imported."""

    def test_import_main(self):
        from diagboost_ts import DiagBoostTS, DiagBoostResult, DiagBoostConfig
        assert DiagBoostTS is not None
        assert DiagBoostResult is not None
        assert DiagBoostConfig is not None

    def test_import_profiling(self):
        from diagboost_ts.preprocessing.profiling import profile_series
        assert callable(profile_series)

    def test_import_diagnostics(self):
        from diagboost_ts.diagnostics.battery import run_diagnostic_battery
        assert callable(run_diagnostic_battery)

    def test_import_transforms(self):
        from diagboost_ts.preprocessing.transformations import TransformationGrid
        assert TransformationGrid is not None

    def test_import_differencing(self):
        from diagboost_ts.preprocessing.differencing import find_minimum_fractional_d
        assert callable(find_minimum_fractional_d)

    def test_import_theme(self):
        from diagboost_ts.reporting.theme import apply_diagboost_theme, CYAN, DARK_BG
        assert callable(apply_diagboost_theme)
        assert isinstance(CYAN, str)

    def test_import_metrics(self):
        from diagboost_ts.utils.math_utils import compute_rmse, compute_mae, compute_mase
        assert callable(compute_rmse)


# ---------------------------------------------------------------------------
# Profiling Tests
# ---------------------------------------------------------------------------

class TestProfiling:
    """Verify series profiling works correctly."""

    def test_profile_basic(self, synthetic_series):
        from diagboost_ts.preprocessing.profiling import profile_series

        profile = profile_series(pd.Series(synthetic_series), 'M', 12)
        assert profile.n == 144
        assert profile.trend_strength > 0.9
        assert profile.seasonal_strength > 0.8
        assert profile.n_outliers_iqr >= 0

    def test_profile_decomposition(self, synthetic_series):
        from diagboost_ts.preprocessing.profiling import profile_series

        profile = profile_series(pd.Series(synthetic_series), 'M', 12)
        assert 'trend' in profile.decomposition
        assert 'seasonal' in profile.decomposition
        assert 'residual' in profile.decomposition
        assert len(profile.decomposition['trend']) == 144


# ---------------------------------------------------------------------------
# Transformation Tests
# ---------------------------------------------------------------------------

class TestTransformations:
    """Verify transformation grid works."""

    def test_grid_apply(self, synthetic_series):
        from diagboost_ts.preprocessing.transformations import TransformationGrid

        grid = TransformationGrid(['none', 'log', 'sqrt'])
        results = grid.apply(synthetic_series)
        assert len(results) >= 1

    def test_grid_select_best(self, synthetic_series):
        from diagboost_ts.preprocessing.transformations import TransformationGrid

        grid = TransformationGrid(['none', 'log', 'sqrt'])
        grid.apply(synthetic_series)
        best = grid.select_best(synthetic_series, cv_folds=3)
        assert best.name is not None
        assert best.rmse > 0


# ---------------------------------------------------------------------------
# Diagnostic Battery Tests
# ---------------------------------------------------------------------------

class TestDiagnostics:
    """Verify diagnostic battery runs without errors."""

    def test_battery_white_noise(self):
        from diagboost_ts.diagnostics.battery import run_diagnostic_battery

        np.random.seed(42)
        white_noise = np.random.normal(0, 1, 100)
        result = run_diagnostic_battery(white_noise)
        assert hasattr(result, 'all_pass')
        assert hasattr(result, 'priority_action')

    def test_battery_autocorrelated(self):
        from diagboost_ts.diagnostics.battery import run_diagnostic_battery

        np.random.seed(42)
        # Create autocorrelated residuals
        n = 100
        residuals = np.zeros(n)
        for i in range(1, n):
            residuals[i] = 0.8 * residuals[i - 1] + np.random.normal(0, 1)

        result = run_diagnostic_battery(residuals)
        assert result.priority_action is not None


# ---------------------------------------------------------------------------
# Metrics Tests
# ---------------------------------------------------------------------------

class TestMetrics:
    """Verify metric computations."""

    def test_rmse(self):
        from diagboost_ts.utils.math_utils import compute_rmse

        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 2.1, 3.1])
        assert abs(compute_rmse(y_true, y_pred) - 0.1) < 1e-10

    def test_mase(self):
        from diagboost_ts.utils.math_utils import compute_mase

        np.random.seed(42)
        y_train = np.random.normal(100, 10, 100)
        y_true = np.random.normal(100, 10, 12)
        y_pred = y_true + np.random.normal(0, 2, 12)
        mase = compute_mase(y_true, y_pred, 12, y_train)
        assert mase > 0
        assert mase < 5  # sanity check


# ---------------------------------------------------------------------------
# End-to-End Tests
# ---------------------------------------------------------------------------

class TestEndToEnd:
    """Full pipeline smoke tests."""

    def test_quick_config(self, synthetic_series):
        from diagboost_ts import DiagBoostTS

        engine = DiagBoostTS(synthetic_series, freq='M', config='quick')
        result = engine.fit(horizon=12)

        assert result.forecast is not None
        assert len(result.forecast) == 12
        assert result.cv_mase > 0
        assert result.cv_mase < 2.0  # should beat random
        assert result.lower_95 is not None
        assert result.upper_95 is not None
        assert len(result.residual_grid) > 0

    def test_custom_config(self, synthetic_series):
        from diagboost_ts import DiagBoostTS, DiagBoostConfig

        config = DiagBoostConfig(
            horizon=6,
            freq='M',
            max_iterations=3,
            models=['sarimax'],
            cv_n_folds=3,
            cv_strategy='expanding',
            transformations=['none', 'log'],
            verbose=0,
        )
        engine = DiagBoostTS(synthetic_series, freq='M', config=config)
        result = engine.fit()

        assert len(result.forecast) == 6
        assert result.cv_mase > 0
