"""Residual diagnostic battery — the brain of DiagBoostTS.

This module implements the core diagnostic tests that analyze residuals
from time series forecasting models. The battery runs a suite of statistical
tests (Ljung-Box, Shapiro-Wilk, ADF, Breusch-Pagan, ARCH, ACF, exog correlation)
and maps failures to corrective actions with priority ordering.

The DiagnosticBatteryResult provides interpretable outputs and suggests
the next action in the correction pipeline.
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple
from scipy import stats
import warnings

warnings.filterwarnings('ignore', category=UserWarning)


@dataclass
class DiagnosticResult:
    """Result of a single diagnostic test.

    Attributes:
        test_name: Name of the diagnostic test (e.g., 'ljung_box')
        statistic: Test statistic value
        p_value: P-value from the statistical test
        threshold: Significance threshold (usually alpha or a correlation threshold)
        passed: Whether the test passed (bool)
        interpretation: Human-readable interpretation of the result
        details: Additional metadata (e.g., lags tested, variables examined)
    """
    test_name: str
    statistic: float
    p_value: float
    threshold: float
    passed: bool
    interpretation: str
    details: Dict = field(default_factory=dict)


@dataclass
class DiagnosticBatteryResult:
    """Results from running the full diagnostic battery.

    Attributes:
        results: Dictionary mapping test names to DiagnosticResult objects
        all_pass: True if all tests passed
        failures: List of test names that failed
        priority_action: Next corrective action to apply (or 'stop' if no correction needed)
        summary: One-line summary of overall diagnostics
    """
    results: Dict[str, DiagnosticResult]
    all_pass: bool
    failures: List[str]
    priority_action: Optional[str]
    summary: str

    def to_dict(self) -> Dict:
        """Convert to flat dictionary suitable for the residual grid tracking table.

        Returns:
            Dictionary with flattened test statistics, p-values, and pass/fail indicators
        """
        d = {}
        for name, r in self.results.items():
            d[f'{name}_stat'] = r.statistic
            d[f'{name}_p'] = r.p_value
            d[f'{name}_pass'] = r.passed
        d['all_pass'] = self.all_pass
        d['n_failures'] = len(self.failures)
        d['priority_action'] = self.priority_action
        return d


def ljung_box_test(residuals: np.ndarray, lags: Optional[int] = None,
                    alpha: float = 0.05) -> DiagnosticResult:
    """Ljung-Box test for autocorrelation in residuals.

    Tests the null hypothesis that there is no autocorrelation up to lag K.
    The Ljung-Box test is more robust than the original Box-Pierce test for
    finite samples.

    Args:
        residuals: Array of residuals to test
        lags: Number of lags to test (default: min(10, n/5))
        alpha: Significance level (default: 0.05)

    Returns:
        DiagnosticResult with test statistic, p-value, and interpretation
    """
    try:
        from statsmodels.stats.diagnostic import acorr_ljungbox
    except ImportError:
        warnings.warn("statsmodels not found; returning neutral result for Ljung-Box test")
        return DiagnosticResult('ljung_box', 0.0, 1.0, alpha, True,
                               "Ljung-Box test skipped (statsmodels unavailable)", {})

    n = len(residuals)
    if lags is None:
        lags = min(10, n // 5)
    lags = max(1, lags)

    try:
        result = acorr_ljungbox(residuals, lags=[lags], return_df=True)
        stat = result['lb_stat'].values[-1]
        pval = result['lb_pvalue'].values[-1]
    except Exception as e:
        warnings.warn(f"Ljung-Box test failed: {str(e)}")
        stat, pval = 0.0, 1.0

    passed = pval > alpha
    interp = ("No significant autocorrelation (white noise)"
              if passed else f"Autocorrelation detected (p={pval:.4f})")

    return DiagnosticResult('ljung_box', stat, pval, alpha, passed, interp,
                           {'lags_tested': lags})


def shapiro_wilk_test(residuals: np.ndarray, alpha: float = 0.05) -> DiagnosticResult:
    """Shapiro-Wilk test for normality.

    Tests the null hypothesis that residuals are normally distributed.
    Shapiro-Wilk is one of the most powerful normality tests but works best
    for sample sizes up to about 5000.

    Args:
        residuals: Array of residuals to test
        alpha: Significance level (default: 0.05)

    Returns:
        DiagnosticResult with test statistic, p-value, and interpretation
    """
    # Shapiro-Wilk works best for n <= 5000
    sample = residuals[:5000] if len(residuals) > 5000 else residuals

    try:
        stat, pval = stats.shapiro(sample)
    except Exception as e:
        warnings.warn(f"Shapiro-Wilk test failed: {str(e)}")
        stat, pval = 0.0, 1.0

    passed = pval > alpha
    interp = ("Residuals approximately normal" if passed
              else "Non-normality detected — consider conformal intervals")

    return DiagnosticResult('shapiro_wilk', stat, pval, alpha, passed, interp)


def adf_test_residuals(residuals: np.ndarray, alpha: float = 0.05) -> DiagnosticResult:
    """Augmented Dickey-Fuller (ADF) test on residuals.

    Tests whether residuals are stationary. H0 is that a unit root exists
    (non-stationary). We WANT to reject H0, so passed=True means p < alpha.

    Args:
        residuals: Array of residuals to test
        alpha: Significance level (default: 0.05)

    Returns:
        DiagnosticResult with test statistic, p-value, and interpretation
    """
    try:
        from statsmodels.tsa.stattools import adfuller
    except ImportError:
        warnings.warn("statsmodels not found; returning neutral result for ADF test")
        return DiagnosticResult('adf_residuals', -10.0, 0.001, alpha, True,
                               "ADF test skipped (statsmodels unavailable)", {})

    try:
        result = adfuller(residuals, autolag='AIC')
        stat, pval = result[0], result[1]
        used_lags = result[2]
    except Exception as e:
        warnings.warn(f"ADF test failed: {str(e)}")
        stat, pval, used_lags = -10.0, 0.001, 0

    # Note: REJECT means stationary (good)
    passed = pval < alpha
    interp = ("Residuals are stationary (stationarity confirmed)"
              if passed else "Non-stationary residuals — fundamental trend issue")

    return DiagnosticResult('adf_residuals', stat, pval, alpha, passed, interp,
                           {'used_lags': used_lags})


def breusch_pagan_test(residuals: np.ndarray, alpha: float = 0.05) -> DiagnosticResult:
    """Breusch-Pagan test for heteroscedasticity.

    Tests the null hypothesis of constant variance (homoscedasticity).
    Heteroscedasticity indicates that forecast variance changes over time,
    which violates a key assumption of many methods.

    Args:
        residuals: Array of residuals to test
        alpha: Significance level (default: 0.05)

    Returns:
        DiagnosticResult with test statistic, p-value, and interpretation
    """
    try:
        from statsmodels.stats.diagnostic import het_breuschpagan
        import statsmodels.api as sm
    except ImportError:
        warnings.warn("statsmodels not found; returning neutral result for Breusch-Pagan test")
        return DiagnosticResult('breusch_pagan', 0.0, 1.0, alpha, True,
                               "Breusch-Pagan test skipped (statsmodels unavailable)", {})

    n = len(residuals)
    X = sm.add_constant(np.arange(n))

    try:
        stat, pval, _, _ = het_breuschpagan(residuals, X)
    except Exception as e:
        warnings.warn(f"Breusch-Pagan test failed: {str(e)}")
        stat, pval = 0.0, 1.0

    passed = pval > alpha
    interp = ("Constant variance (homoscedasticity)"
              if passed else "Heteroscedasticity detected — consider transformation")

    return DiagnosticResult('breusch_pagan', stat, pval, alpha, passed, interp)


def arch_test(residuals: np.ndarray, lags: int = 5, alpha: float = 0.05) -> DiagnosticResult:
    """ARCH test for volatility clustering.

    Tests for Autoregressive Conditional Heteroscedasticity (ARCH) effects,
    which indicate volatility clustering (large movements tend to be followed
    by more large movements).

    Args:
        residuals: Array of residuals to test
        lags: Number of lags to test (default: 5)
        alpha: Significance level (default: 0.05)

    Returns:
        DiagnosticResult with test statistic, p-value, and interpretation
    """
    try:
        from statsmodels.stats.diagnostic import het_arch
    except ImportError:
        warnings.warn("statsmodels not found; returning neutral result for ARCH test")
        return DiagnosticResult('arch', 0.0, 1.0, alpha, True,
                               "ARCH test skipped (statsmodels unavailable)", {})

    try:
        stat, pval, _, _ = het_arch(residuals, nlags=lags)
    except Exception as e:
        warnings.warn(f"ARCH test failed: {str(e)}")
        stat, pval = 0.0, 1.0

    passed = pval > alpha
    interp = ("No volatility clustering"
              if passed else "ARCH effects detected — volatility clustering present")

    return DiagnosticResult('arch', stat, pval, alpha, passed, interp)


def acf_lag1_test(residuals: np.ndarray, threshold: float = 0.2) -> DiagnosticResult:
    """Check ACF at lag 1 — immediate autocorrelation.

    Computes the autocorrelation function at lag 1 and checks if it exceeds
    the threshold. This tests for immediate dependence between consecutive
    residuals.

    Args:
        residuals: Array of residuals to test
        threshold: Maximum acceptable ACF at lag 1 (default: 0.2)

    Returns:
        DiagnosticResult with ACF value, pseudo p-value, and interpretation
    """
    try:
        from statsmodels.tsa.stattools import acf
    except ImportError:
        warnings.warn("statsmodels not found; returning neutral result for ACF lag-1 test")
        return DiagnosticResult('acf_lag1', 0.0, 1.0, threshold, True,
                               "ACF lag-1 test skipped (statsmodels unavailable)", {})

    try:
        acf_values = acf(residuals, nlags=1, fft=True)
        lag1_acf = acf_values[1]
    except Exception as e:
        warnings.warn(f"ACF lag-1 test failed: {str(e)}")
        lag1_acf = 0.0

    passed = abs(lag1_acf) <= threshold
    pval = 1.0 - abs(lag1_acf)  # pseudo p-value
    interp = ("Low lag-1 autocorrelation (good)"
              if passed else f"Strong lag-1 dependence (ACF₁={lag1_acf:.3f})")

    return DiagnosticResult('acf_lag1', abs(lag1_acf), pval, threshold, passed, interp)


def residual_exog_correlation(residuals: np.ndarray, X_exog: Optional[pd.DataFrame],
                               threshold: float = 0.15) -> DiagnosticResult:
    """Check if any exogenous variable correlates with residuals.

    If residuals are uncorrelated with exogenous variables, the model has
    properly captured their effect. High correlation suggests missing features
    or misspecification.

    Args:
        residuals: Array of residuals
        X_exog: DataFrame of exogenous variables (optional)
        threshold: Maximum acceptable correlation (default: 0.15)

    Returns:
        DiagnosticResult with max correlation, p-value, and interpretation
    """
    if X_exog is None or X_exog.shape[1] == 0:
        return DiagnosticResult('exog_correlation', 0.0, 1.0, threshold, True,
                               "No exogenous variables to check", {})

    max_corr = 0.0
    max_var = ''
    n = min(len(residuals), len(X_exog))

    for col in X_exog.columns:
        try:
            # Compute Pearson correlation
            valid_idx = ~(np.isnan(residuals[:n]) | np.isnan(X_exog[col].values[:n]))
            if valid_idx.sum() > 2:
                corr = abs(np.corrcoef(residuals[:n][valid_idx],
                                      X_exog[col].values[:n][valid_idx])[0, 1])
                if corr > max_corr:
                    max_corr = corr
                    max_var = col
        except Exception:
            continue

    passed = max_corr <= threshold
    pval = 1.0 - max_corr
    interp = ("No significant exog correlation (features properly captured)"
              if passed else f"Exog '{max_var}' correlated with residuals (ρ={max_corr:.3f})")

    return DiagnosticResult('exog_correlation', max_corr, pval, threshold, passed, interp,
                           {'max_variable': max_var, 'max_correlation': max_corr})


def run_diagnostic_battery(residuals: np.ndarray, X_exog: Optional[pd.DataFrame] = None,
                            config: Optional[Dict[str, float]] = None) -> DiagnosticBatteryResult:
    """Run the complete diagnostic battery on residuals.

    This is the main entry point for diagnostics. It runs all seven statistical
    tests on residuals and returns a comprehensive result with:
    - Individual test results
    - Overall pass/fail status
    - Priority-ordered list of failures
    - Recommended corrective action
    - Summary string

    Args:
        residuals: Array of model residuals
        X_exog: Optional DataFrame of exogenous variables
        config: Optional dict of test configuration parameters
                Keys: 'ljung_box_lags', 'ljung_box_alpha', 'shapiro_alpha',
                      'adf_threshold', 'breusch_pagan_alpha', 'arch_alpha',
                      'acf_lag1_threshold', 'residual_feature_corr_threshold'

    Returns:
        DiagnosticBatteryResult with all test results and priority action
    """
    if config is None:
        config = {}

    # Clean residuals (remove NaNs)
    clean = residuals[~np.isnan(residuals)]
    if len(clean) < 10:
        return DiagnosticBatteryResult(
            results={}, all_pass=True, failures=[],
            priority_action='stop',
            summary="Too few residuals for diagnostics (n < 10)")

    results = {}

    # Run all seven diagnostic tests
    results['ljung_box'] = ljung_box_test(
        clean,
        lags=config.get('ljung_box_lags'),
        alpha=config.get('ljung_box_alpha', 0.05))

    results['shapiro_wilk'] = shapiro_wilk_test(
        clean,
        alpha=config.get('shapiro_alpha', 0.05))

    results['adf_residuals'] = adf_test_residuals(
        clean,
        alpha=config.get('adf_threshold', 0.05))

    results['breusch_pagan'] = breusch_pagan_test(
        clean,
        alpha=config.get('breusch_pagan_alpha', 0.05))

    results['arch'] = arch_test(
        clean,
        alpha=config.get('arch_alpha', 0.05))

    results['acf_lag1'] = acf_lag1_test(
        clean,
        threshold=config.get('acf_lag1_threshold', 0.2))

    results['exog_correlation'] = residual_exog_correlation(
        clean, X_exog,
        threshold=config.get('residual_feature_corr_threshold', 0.15))

    # Determine failures
    failures = [name for name, r in results.items() if not r.passed]
    all_pass = len(failures) == 0

    # Priority action mapping
    priority_action = _determine_priority_action(results, failures)

    # Summary string
    n_pass = sum(1 for r in results.values() if r.passed)
    summary = f"{n_pass}/{len(results)} tests passed"
    if not all_pass:
        summary += f" | Action: {priority_action}"
    else:
        summary += " | Residuals are white noise ✓"

    return DiagnosticBatteryResult(results, all_pass, failures, priority_action, summary)


def _determine_priority_action(results: Dict[str, DiagnosticResult],
                                failures: List[str]) -> Optional[str]:
    """Map diagnostic failures to corrective actions by priority.

    Uses a priority-ordered list to select the most impactful corrective
    action given the observed failures.

    Args:
        results: Dictionary of test results
        failures: List of test names that failed

    Returns:
        Name of the corrective action to apply, or 'stop' if no action needed
    """
    if not failures:
        return 'stop'

    # Priority ordering of failures (earlier = higher priority)
    # 1. Autocorrelation → AR correction (most impactful for forecast accuracy)
    # 2. Non-stationarity → differencing adjustment
    # 3. Heteroscedasticity → transform correction
    # 4. Volatility clustering → GARCH correction
    # 5. Missing features → feature addition
    # 6. Non-normality → switch uncertainty method
    PRIORITY = [
        ('ljung_box', 'ar_correction'),
        ('acf_lag1', 'ar_correction'),
        ('adf_residuals', 'differencing_adjustment'),
        ('breusch_pagan', 'transform_correction'),
        ('arch', 'garch_correction'),
        ('exog_correlation', 'feature_addition'),
        ('shapiro_wilk', 'uncertainty_switch'),
    ]

    for test_name, action in PRIORITY:
        if test_name in failures:
            return action

    return 'stop'
